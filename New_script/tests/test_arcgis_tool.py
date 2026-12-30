# -*- coding: utf-8 -*-
"""
ArcGIS toolbox without ArcGIS: fields, tooltips and the messages shown before the run.
Run:  python -m pytest New_script/tests -q
"""
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

ARC = Path(__file__).resolve().parents[1] / "codes" / "STARR_ArcGISPro"
sys.path.insert(0, str(ARC))
import make_tool_help as mth  # noqa: E402

TOOLS = [c() for c in mth.load_toolbox().Toolbox().tools]


@pytest.mark.parametrize("tool", TOOLS, ids=lambda t: type(t).__name__)
def test_every_field_has_a_tooltip_and_the_files_are_up_to_date(tool, tmp_path):
    names = [p.name for p in tool.getParameterInfo()]
    assert len(names) == len(set(names)) and not [n for n in names if len(mth.PARAM_HELP.get(n, "")) < 30]
    f = ARC / f"STARR_SEMDB.{type(tool).__name__}.pyt.xml"
    assert f.read_text(encoding="utf-8") == mth.tool_xml(tool), "run make_tool_help.py"
    root = ET.parse(f).getroot()
    assert [p.get("name") for p in root.iter("param")] == names


def fields(tool, **values):
    params = tool.getParameterInfo()
    p = {q.name: q for q in params}
    for k, v in values.items():
        p[k].value = v
    tool.updateParameters(params)
    tool.updateMessages(params)
    return p


AGB = {n: "x.tif" for n in ("agb_control_t0", "agb_control_y", "agb_project_t0", "agb_project_y")}


def test_messages_before_the_run():
    p = fields(TOOLS[0])
    assert p["donor_exclusions"].message[0] == "WARNING" and p["agb_control_t0"].message[0] == "ERROR"
    assert p["carbon_model_prediction_se"].message[0] == "ERROR"
    p = fields(TOOLS[0], run_step_05=False, donor_exclusions="excl.shp")
    assert not [q.name for q in p.values() if q.message]
    assert not p["agb_control_t0"].enabled and p["t0_year"].enabled and p["donor_exclusions"].enabled
    p = fields(TOOLS[0], donor_exclusions="excl.shp", carbon_model_prediction_se=0.1, monitoring_year=2024, **AGB)
    assert [q.name for q in p.values() if q.message] == ["monitoring_year"]             # 6 years after 2018
    p = fields(TOOLS[0], donor_exclusions="excl.shp", carbon_model_prediction_se=0.1, monitoring_year=2024,
               previous_monitoring_year=2019, **AGB)
    assert not [q.name for q in p.values() if q.message]


def test_every_tooltip_belongs_to_a_field():
    assert set(mth.PARAM_HELP) == {p.name for t in TOOLS for p in t.getParameterInfo()}


def test_a_new_run_does_not_use_modules_left_in_memory(monkeypatch):
    """ArcGIS Pro keeps Python open: after an update the old starr_preregistration was still used."""
    import types
    toolbox = mth.load_toolbox()
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setitem(sys.modules, "starr_preregistration", types.ModuleType("starr_preregistration"))
    toolbox._fresh_imports()
    s02 = toolbox._load("s02", "02_STARR_matching_data_weights.py", toolbox._STEPS)
    assert Path(s02.prereg.__file__) == ARC / "steps" / "starr_preregistration.py"
    assert hasattr(s02.prereg, "add_vegetation_history")


@pytest.mark.parametrize("text, number", [("0,47", 0.47), ("0.47", 0.47), ("10.618,9", 10618.9), ("10,618.9", 10618.9),
                                          ("10618,9", 10618.9), ("4000", 4000.0), ("0,313", 0.313), ("1 200,5", 1200.5)])
def test_numbers_with_a_comma_keep_their_decimals(text, number):
    assert mth.load_toolbox()._number(text) == pytest.approx(number)


def test_decimal_fields_are_read_from_the_text_and_checked():
    """ArcGIS Pro in Italian: the field shows 0,47 and .value gives 0.0."""
    toolbox = mth.load_toolbox()
    tool = toolbox.STARRStep05Tool()
    p = {q.name: q for q in tool.getParameterInfo()}

    class Field:
        def __init__(self, name, text, value):
            self.name, self.valueAsText, self.value, self.error = name, text, value, None

        def setErrorMessage(self, m):
            self.error = m

    every = [q for c in toolbox.Toolbox().tools for q in c().getParameterInfo()]
    assert p and set(toolbox.DECIMAL_FIELDS) == {q.name for q in every if q.datatype == "GPDouble"}
    f = Field("biomass_to_carbon_fraction", "0,47", 0.0)
    assert toolbox._value(f) == 0.47
    bad = {n: Field(n, t, 0.0) for n, t in (("biomass_to_carbon_fraction", "47"), ("root_to_shoot_ratio", "0,4"), ("block_size_m", "abc"))}
    toolbox._check_numbers(bad)
    assert bad["biomass_to_carbon_fraction"].error and bad["block_size_m"].error and not bad["root_to_shoot_ratio"].error
