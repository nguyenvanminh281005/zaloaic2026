"""Offline inspection of failed train episodes. Never attached to the inference agent."""
from __future__ import annotations

from collections import Counter
from decimal import Decimal
import json
from pathlib import Path
import re
import unicodedata


def fold(value):
    value=unicodedata.normalize('NFD',str(value).lower().replace('đ','d'))
    return ''.join(c for c in value if unicodedata.category(c)!='Mn')


REASONS = {
    'No unambiguous sales source or single resolved period':
        ('source_or_time_unresolved','Planner chưa xác định được một nguồn bán hàng hoặc một kỳ thời gian duy nhất.',
         'Kiểm tra ánh xạ tên cột và kết quả resolve thời gian riêng; bổ sung xử lý nhiều kỳ nếu câu hỏi cần.'),
    'Requires a dedicated debt/stock/cost/purchase/delivery plan':
        ('missing_business_plan','Planner chủ động từ chối nhóm công nợ/tồn kho/giá vốn/nhập/giao hàng.',
         'Bổ sung kế hoạch theo sổ phát sinh và mốc thời gian; không thay bằng tổng doanh thu.'),
    'Requires explicit ingredient/prescription/customer plan':
        ('missing_dimension_plan','Thiếu kế hoạch theo hoạt chất, kê đơn hoặc khách hàng.',
         'Nối danh mục qua khóa đã kiểm tra duy nhất; xác định đúng tập sản phẩm/khách trước khi cộng.'),
    'Revenue request needs additional grouping or comparison':
        ('missing_group_or_comparison','Yêu cầu cần nhóm, đối tượng hoặc kỳ so sánh mà nhánh tổng doanh thu chưa xử lý.',
         'Tách số đo từng nhóm/kỳ, kiểm tra mẫu số và thứ tự đầu ra theo câu hỏi.'),
    'Subset value not resolved':
        ('entity_unresolved','Chưa nhận diện được giá trị nhóm/kênh/thanh toán trong dữ liệu.',
         'Khám phá DISTINCT trên cột phù hợp, đối chiếu tên gốc/README rồi lọc giá trị thực tế.'),
    'Unknown numerator subset':
        ('numerator_unresolved','Chưa xác định được tập con làm tử số tỷ lệ.',
         'Xác định điều kiện tử số và giữ đúng phạm vi mẫu số theo luật.'),
    'Missing customer identity':
        ('customer_identity_unresolved','Planner chưa ánh xạ được định danh/tên khách.',
         'Đọc schema và README để tìm khóa khách; phân biệt thiếu ánh xạ với dữ liệu thực sự không có.'),
    'Missing base quantity or item identity':
        ('product_quantity_unresolved','Planner chưa ánh xạ được số lượng cơ bản hoặc định danh hàng.',
         'Kiểm tra cột số lượng quy đổi, danh mục đơn vị và khóa/tên hàng.'),
    'Missing order timestamp for shift':
        ('order_time_unresolved','Planner chưa ánh xạ được giờ tạo đơn để lọc ca.',
         'Tìm giờ đặt trong schema/README; không dùng ngày giao hoặc giờ trả hàng thay thế.'),
    'No authored plan for this question yet':
        ('intent_not_implemented','Chưa có nhánh kế hoạch phù hợp với câu hỏi.',
         'Phân loại yêu cầu từ câu hỏi và luật, bổ sung một kế hoạch có kiểm thử trước khi sinh lại.'),
}


def difference(prediction, reference, limit):
    if prediction.get('type')!=reference.get('type'):
        return {'kind':'type_mismatch','predicted_type':prediction.get('type'),'expected_type':reference.get('type')}
    actual,expected=prediction.get('answer'),reference.get('answer')
    if type(actual) in (int,float) and type(expected) in (int,float):
        delta=Decimal(str(actual))-Decimal(str(expected))
        return {'kind':'numeric_mismatch','actual':actual,'expected':expected,'actual_minus_expected':str(delta)}
    if isinstance(actual,list) and isinstance(expected,list):
        return {'kind':'list_mismatch','actual_length':len(actual),'expected_length':len(expected),
                'first_differences':[{'index':i,'actual':actual[i] if i<len(actual) else None,
                                      'expected':expected[i] if i<len(expected) else None}
                                     for i in range(max(len(actual),len(expected)))
                                     if i>=len(actual) or i>=len(expected) or actual[i]!=expected[i]][:limit]}
    if isinstance(actual,dict) and isinstance(expected,dict):
        return {'kind':'table_or_object_mismatch','actual_columns':actual.get('columns'),
                'expected_columns':expected.get('columns'),'actual_rows':actual.get('rows',[])[:limit],
                'expected_rows':expected.get('rows',[])[:limit]}
    return {'kind':'value_mismatch','actual':actual,'expected':expected,
            'note':'Đối chiếu tên/alias và quy tắc chuẩn hóa trước khi kết luận khác về nghiệp vụ.'}


class TrajectoryDiagnostics:
    def __init__(self, run_dir):
        self.run_dir=Path(run_dir).resolve()
        self.records={}
        with (self.run_dir/'unresolved.jsonl').open(encoding='utf-8') as handle:
            for line in handle:
                if line.strip():
                    record=json.loads(line)
                    if record['id'] in self.records:
                        raise ValueError('Duplicate unresolved ID: '+record['id'])
                    self.records[record['id']]=record

    def safe_path(self, relative):
        path=(self.run_dir/relative).resolve()
        if self.run_dir not in path.parents:
            raise ValueError('Evidence path escapes run directory')
        return path

    def inspect_failure(self, question_id: str, include_reference: bool, preview_rows: int) -> dict:
        """Inspect one unresolved train ID. All arguments required. No SQL/model execution.

        Returns confirmed findings separately from hypotheses and suggested checks.
        include_reference=true is for offline train audit only; never use as an inference tool.
        """
        if not isinstance(question_id,str) or not question_id:
            raise ValueError('question_id must be a nonempty exact unresolved ID')
        if type(include_reference) is not bool:
            raise ValueError('include_reference must be boolean')
        if type(preview_rows) is not int or not 0<=preview_rows<=20:
            raise ValueError('preview_rows must be an integer between 0 and 20')
        if question_id not in self.records:
            raise ValueError('ID not present in unresolved.jsonl: '+question_id)
        record=self.records[question_id]
        findings=[]
        hypotheses=[]
        reason=record.get('reason','')
        status=record.get('status')
        prediction=record.get('final_answer',{})
        reference=record.get('reference') if include_reference else None
        calls=record.get('tool_calls',[])
        plan=record.get('plan',{})
        query=plan.get('query')
        if status=='unsupported':
            category,message,fix=REASONS.get(reason,('planner_declined',reason or 'Planner không sinh query.','Kiểm tra câu hỏi, schema và nhánh planner.'))
            findings.append({'code':category,'evidence':reason,'explanation':message})
            checks=[fix]
            stage='planning'
        elif status in ('planning_error','ingestion_error','execution_error'):
            category=status
            stage={'planning_error':'planning','ingestion_error':'ingestion','execution_error':'execution'}[status]
            findings.append({'code':status,'evidence':reason})
            checks=['Sửa lỗi được ghi trong evidence rồi chạy lại trong workspace mới; chưa sửa đáp án theo nhãn.']
        elif prediction.get('type')=='abstain':
            category='format_or_empty_result'
            stage='result_formatting'
            findings.append({'code':'formatted_as_abstain','evidence':prediction})
            checks=['Kiểm tra SQL có trả NULL, 0 dòng, nhiều dòng cho đáp án vô hướng hoặc kiểu không phù hợp hay không.']
        else:
            category='answer_mismatch'
            stage='answer_comparison'
            findings.append({'code':'executed_but_not_reference_matched','evidence':record.get('verification',{})})
            checks=['Đối chiếu kỳ thời gian, mức dòng/đơn, điều kiện trạng thái, đơn vị quy đổi và thứ tự đồng hạng.']
        normalized=fold(record.get('question',''))
        requested=re.search(r'\btop\s*(\d+)|\b(\d+)\s+(?:mat hang|san pham|khach)',normalized)
        actual_limit=re.search(r'\bLIMIT\s+(\d+)\s*$',query or '',re.I)
        if requested and actual_limit:
            n=int(requested.group(1) or requested.group(2))
            if n!=int(actual_limit.group(1)):
                findings.append({'code':'top_k_limit_mismatch','requested':n,'sql_limit':int(actual_limit.group(1)),
                                 'evidence':actual_limit.group(0)})
                checks.insert(0,'Sửa nhận diện top-K và type list trước khi xếp hạng; kiểm tra lại tie-break theo mã.')
                category='top_k_limit_mismatch'
        if query and 'GROUP BY customer_id,customer_name' in query:
            hypotheses.append({'code':'customer_name_may_split_one_id',
                'explanation':'Nhóm đồng thời mã và tên có thể tách một mã khách thành nhiều nhóm nếu có biến thể tên.',
                'confirmed':False,'next_check':'Đếm DISTINCT tên theo mã khách trong kỳ; chưa có bằng chứng từ kết quả tổng hợp hiện tại.'})
        if query and record.get('plan',{}).get('intent')=='revenue_total':
            hypotheses.append({'code':'whole_shop_sum_may_miss_requested_subset','confirmed':False,
                'next_check':'Đọc lại câu hỏi để kiểm tra có yêu cầu nhóm hàng, đối tượng, ca hoặc kênh chưa được lọc.'})
        context=None
        if record.get('context'):
            try:
                context=json.loads(self.safe_path(record['context']).read_text(encoding='utf-8'))
            except (OSError,ValueError) as exc:
                findings.append({'code':'context_evidence_unavailable','evidence':str(exc)})
        result_evidence=[]
        for call in calls:
            obs=call.get('observation',{})
            evidence={'tool':call.get('name'),'arguments':call.get('arguments'),
                      'ok':obs.get('ok'),'error':obs.get('error'),'schema':obs.get('schema'),
                      'row_count':obs.get('row_count'),'truncated':obs.get('truncated'),
                      'remaining_calls':obs.get('remaining_calls'),'saved_preview':[]}
            if obs.get('ok') and record.get('workspace'):
                try:
                    view=obs.get('view_name','')
                    if not re.fullmatch(r'step_\d+',view):
                        raise ValueError('Invalid view name in log')
                    path=self.safe_path(str(Path(record['workspace'])/(view+'.jsonl')))
                    count=0
                    with path.open(encoding='utf-8') as handle:
                        for line in handle:
                            if line.strip():
                                row=json.loads(line)
                                if len(evidence['saved_preview'])<preview_rows:
                                    evidence['saved_preview'].append(row)
                                count+=1
                    evidence['saved_row_count']=count
                    if count!=obs.get('row_count'):
                        findings.append({'code':'artifact_row_count_mismatch','logged':obs.get('row_count'),'saved':count})
                    rows=evidence['saved_preview']
                    if count==0 or (count==1 and rows and all(v is None for v in rows[0])):
                        findings.append({'code':'empty_or_null_sql_result','evidence':{'row_count':count,'preview':rows}})
                except (OSError,ValueError) as exc:
                    findings.append({'code':'sql_artifact_unavailable','evidence':str(exc)})
            result_evidence.append(evidence)
        return {'question_id':question_id,'business_id':record.get('business_id'),
                'question':record.get('question'),'as_of_date':record.get('as_of_date'),
                'offline_only':True,'status':status,'stage':stage,'category':category,
                'confirmed_findings':findings,'hypotheses':hypotheses,'suggested_checks':checks,
                'prediction':prediction,'reference':reference,
                'comparison':difference(prediction,reference,preview_rows) if reference else {'enabled':False},
                'plan':plan,'tool_evidence':result_evidence,
                'schema':{t:m.get('column_types',{}) for t,m in (context or {}).get('tables',{}).items()},
                'diagnosis_limit':'Giải thích dựa trên log và artifact; nguyên nhân nghiệp vụ chưa có kiểm tra trực tiếp chỉ là giả thuyết.'}

    def as_langchain_tool(self):
        """Explicit opt-in for a separate offline audit agent; not production inference."""
        from langchain_core.tools import StructuredTool
        from pydantic import BaseModel, ConfigDict, StrictStr, StrictBool, StrictInt, Field

        class InspectFailureArgs(BaseModel):
            model_config=ConfigDict(extra='forbid')
            question_id: StrictStr
            include_reference: StrictBool
            preview_rows: StrictInt=Field(ge=0,le=20)

        return StructuredTool.from_function(self.inspect_failure,name='inspect_failure',
            args_schema=InspectFailureArgs,description=self.inspect_failure.__doc__)

    def write_report(self, output_dir, include_reference=False, preview_rows=3):
        output_dir=Path(output_dir)
        output_dir.mkdir(parents=True,exist_ok=True)
        groups=Counter()
        with (output_dir/'diagnostics.jsonl').open('w',encoding='utf-8') as handle:
            for qid in self.records:
                diagnosis=self.inspect_failure(qid,include_reference,preview_rows)
                groups[diagnosis['category']]+=1
                handle.write(json.dumps(diagnosis,ensure_ascii=False)+'\n')
        summary={'total_unresolved':len(self.records),'categories':dict(groups),
                 'include_reference':include_reference,'source_run':str(self.run_dir),
                 'note':'Các nhóm mô tả lỗi quan sát được; không khẳng định tất cả nguyên nhân nghiệp vụ đã xác minh.'}
        (output_dir/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
        lines=['# Chẩn đoán câu chưa đạt','',f"Tổng: {len(self.records)} câu.",'',
               '| Nhóm | Số câu |','|---|---:|']
        lines += [f'| {name} | {n} |' for name,n in groups.most_common()]
        lines += ['', 'Chi tiết từng câu: `diagnostics.jsonl`. Findings là bằng chứng từ log; hypotheses cần truy vấn kiểm tra tiếp.',
                  'Đây là công cụ audit offline, không đưa đáp án chuẩn vào agent trả lời câu hỏi.']
        (output_dir/'README.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
        return summary
