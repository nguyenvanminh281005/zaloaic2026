"""Expose base-unit quantities from explicit product/unit conversion tables (§3, §10).

Keep source quantities unchanged. Match both product and selling unit so a box
and a bottle of the same product cannot multiply a sales row through a join.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.ingest import BusinessDatabase


BASE_QUANTITY = "so_luong_quy_doi"
_KEYS = ("ma_hang", "ma_san_pham", "ma_sp", "ten_san_pham", "ten_hang", "ten_sp")
_QUANTITIES = ("so_luong", "so_luong_hang", "so_luong_san_pham", "sl", "sl_ban", "slg", "sluong")
_EXISTING_BASE = (BASE_QUANTITY, "quy_ra_dv_le", "so_luong_co_ban")
_UNITS = ("don_vi_tinh", "don_vi_tinh_ban", "dvt", "don_vi")
_MAP_UNITS = ("don_vi_quy_doi", "don_vi_lon")
_FACTORS = ("ti_le_quy_doi", "ty_le_quy_doi", "he_so_quy_doi")


def _q(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _text(ref: str) -> str:
    return f"LOWER(TRIM(CAST({ref} AS VARCHAR)))"


def add_base_quantity_columns(db: BusinessDatabase) -> None:
    maps = []
    for table, meta in db.tables.items():
        unit = next((c for c in _MAP_UNITS if c in meta.column_types), None)
        factor = next((c for c in _FACTORS if c in meta.column_types), None)
        if unit and factor:
            maps.append((table, meta, unit, factor))

    for table, meta in list(db.tables.items()):
        if BASE_QUANTITY in meta.column_types:
            continue
        existing = next((c for c in _EXISTING_BASE if c in meta.column_types), None)
        expression = _q(existing) if existing else None
        if not existing:
            qty = next((c for c in _QUANTITIES if c in meta.column_types), None)
            unit = next((c for c in _UNITS if c in meta.column_types), None)
            if not qty or not unit:
                continue
            candidates = []
            for map_table, map_meta, map_unit, factor in maps:
                if map_table == table:
                    continue
                key = next((c for c in _KEYS if c in meta.column_types and c in map_meta.column_types), None)
                if key:
                    candidates.append((map_table, map_unit, factor, key))
            # Multiple competing conversion sources require explicit planning.
            if len(candidates) != 1:
                continue
            map_table, map_unit, factor, key = candidates[0]
            factor_ref = f"TRY_CAST({_q(factor)} AS DOUBLE)"
            conflicts = db.conn.execute(
                f"SELECT 1 FROM {_q(map_table)} GROUP BY {_text(_q(key))}, {_text(_q(map_unit))} "
                f"HAVING COUNT(DISTINCT {factor_ref}) != 1 OR COUNT({factor_ref}) != COUNT(*) "
                f"OR MIN({factor_ref}) <= 0 LIMIT 1"
            ).fetchone()
            invalid_qty = db.conn.execute(
                f"SELECT 1 FROM {_q(table)} WHERE {_q(qty)} IS NOT NULL "
                f"AND TRY_CAST({_q(qty)} AS DOUBLE) IS NULL LIMIT 1"
            ).fetchone()
            if conflicts or invalid_qty:
                continue
            match = (
                f"{_text('m.' + _q(key))} = {_text(_q(table) + '.' + _q(key))} AND "
                f"{_text('m.' + _q(map_unit))} = {_text(_q(table) + '.' + _q(unit))}"
            )
            # §10: a product/unit with no conversion entry is a base unit (factor 1).
            # MAX collapses identical lookup rows; conflicts above prevent arbitrary factors.
            expression = (
                f"TRY_CAST({_q(qty)} AS DOUBLE) * COALESCE((SELECT MAX(TRY_CAST(m.{_q(factor)} AS DOUBLE)) "
                f"FROM {_q(map_table)} m WHERE {match}), 1)"
            )
        db.conn.execute(f"ALTER TABLE {_q(table)} ADD COLUMN {_q(BASE_QUANTITY)} DOUBLE")
        db.conn.execute(f"UPDATE {_q(table)} SET {_q(BASE_QUANTITY)} = {expression}")
        meta.column_types[BASE_QUANTITY] = "DOUBLE"
        meta.column_mapping[BASE_QUANTITY] = "Số lượng quy về đơn vị cơ bản (đã nhân hệ số; không nhân lại)"
