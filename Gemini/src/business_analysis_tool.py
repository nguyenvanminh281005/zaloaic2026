"""Structured deterministic business analysis, with real read evidence and no labels."""
from __future__ import annotations
from dataclasses import replace
import datetime as dt
import json
from pathlib import Path
import time
import threading
from types import SimpleNamespace

from src.standard_tools import StandardTools
from src.business_schema import ExtendedStandardTools
from src.question_normalizer import normalize_question
from src.time_resolver import question_periods, normalize_time_text
from src.temporal import SolarLunarCalendar
from src.react_sql import validate_query
from src.answerability import check_answerability
from src.analysis_periods import analysis_periods


OPERATIONS=('auto','check_answerability','debt','stock_value','stock_unit_split','closest_expiring_lot',
            'expiring_stock_items','lot_inventory_cost','purchase_average_price',
            'top_purchase_supplier','gross_profit_total','net_profit_total',
            'active_ingredient_revenue','nonprescription_revenue','prescription_revenue_share',
            'customer_order_frequency','unsold_items','products_in_min_orders')


class ReadRecorder:
    def __init__(self,db,directory):
        self.db,self.directory=db,Path(directory)
        self.directory.mkdir(parents=True,exist_ok=True)
        self.reads=[]
        self.bytes=0

    def execute(self,query,params=None):
        if len(self.reads)>=40:
            raise ValueError('Business tool exceeded 40 internal SELECTs')
        query=validate_query(query,set(self.db.tables))
        cursor=self.db.conn.execute(query,params or [])
        schema=[{'name':c[0],'type':str(c[1])} for c in cursor.description]
        path=self.directory/f'read_{len(self.reads)+1:02d}.jsonl'
        rows=[]
        with path.open('w',encoding='utf-8') as output:
            while True:
                batch=cursor.fetchmany(256)
                if not batch:
                    break
                for row in batch:
                    line=json.dumps(list(row),ensure_ascii=False,default=str)
                    self.bytes+=len(line.encode('utf-8'))
                    if self.bytes>64*1024*1024 or len(rows)>=200000:
                        raise ValueError('Business source-read resource limit exceeded')
                    output.write(line+'\n')
                    rows.append(row)
        self.reads.append({'query':query,'params':params or [],'schema':schema,'row_count':len(rows),
                           'artifact':str(path.relative_to(self.directory.parent))})
        return SimpleNamespace(fetchall=lambda:rows)


class BusinessAnalysisTool:
    def __init__(self,db,question,rulebook,directory,calendar=None):
        self.db,self.question,self.rulebook=db,question,rulebook
        self.directory=Path(directory)
        self.calendar=calendar
        self.sequence=0

    def analyze_business(self,operation:str,start_date:str|None,end_date:str|None):
        """Analyze the fixed current question using audited debt, stock, expiry, purchase,
        ingredient, profit or customer-frequency algorithms. All three arguments required.
        operation: auto or a documented operation; auto requires both dates=null and resolves
        periods from question/as_of_date. Explicit operations require ISO start_date/end_date.
        Returns computed answer and actual read evidence, or unsupported; never reads labels.
        """
        started=time.perf_counter()
        self.sequence+=1
        reads=ReadRecorder(self.db,self.directory/f'analysis_{self.sequence:02d}_reads')
        wrapped=SimpleNamespace(conn=reads,tables=self.db.tables,readme_text=self.db.readme_text)
        engine=ExtendedStandardTools(wrapped)
        timer=threading.Timer(20,self.db.conn.interrupt)
        timer.start()
        try:
            if operation not in OPERATIONS:
                raise ValueError('Unknown operation')
            normalized=normalize_question(self.question['question'])
            periods=analysis_periods(normalized,self.question['as_of_date'],self.calendar)
            if operation=='auto':
                if start_date is not None or end_date is not None:
                    raise ValueError('auto requires start_date=null,end_date=null')
                result=check_answerability(engine,normalized,periods)
                if result is None:
                    result=engine.solve(normalized,periods,self.question['as_of_date'],self.rulebook)
            else:
                if not start_date or not end_date:
                    raise ValueError('Explicit operation requires both ISO dates')
                if dt.date.fromisoformat(start_date)>dt.date.fromisoformat(end_date):
                    raise ValueError('start_date must not exceed end_date')
                q=normalize_time_text(normalized)
                method=getattr(engine,operation,None)
                if operation=='check_answerability':
                    result=check_answerability(engine,normalized,[{'ok':True,'start':start_date,'end':end_date}])
                elif operation=='debt':
                    result=method(q,start_date,end_date,self.rulebook)
                elif operation in ('stock_value','stock_unit_split','closest_expiring_lot'):
                    result=method(q,end_date,self.question['as_of_date'])
                elif operation in ('expiring_stock_items','lot_inventory_cost'):
                    result=method(start_date,end_date,self.question['as_of_date'])
                elif operation in ('purchase_average_price','active_ingredient_revenue','customer_order_frequency','unsold_items','products_in_min_orders'):
                    result=method(q,start_date,end_date)
                else:
                    result=method(start_date,end_date)
            if result is None:
                return {'ok':False,'unsupported':True,'error':'Operation cannot resolve this request with unambiguous evidence',
                        'periods':periods,'reads':reads.reads,'runtime_ms':round((time.perf_counter()-started)*1000,2)}
            answer={'id':self.question['id'],**result.answer}
            path=self.directory/f'analysis_{self.sequence:02d}_result.json'
            payload={'answer':answer,'evidence':result.evidence,'reads':reads.reads}
            encoded=json.dumps(payload,ensure_ascii=False,default=str)
            if len(encoded.encode('utf-8'))>16000:
                raise ValueError('Business response exceeds 16000-byte observation limit')
            path.write_text(encoded,encoding='utf-8')
            return {'ok':True,'answer':answer,'evidence':result.evidence,'reads':reads.reads,
                    'result_artifact':path.name,'runtime_ms':round((time.perf_counter()-started)*1000,2)}
        except Exception as exc:
            return {'ok':False,'error':f'{type(exc).__name__}: {str(exc)[:1200]}','reads':reads.reads,
                    'runtime_ms':round((time.perf_counter()-started)*1000,2)}
        finally:
            timer.cancel()
            timer.join()
