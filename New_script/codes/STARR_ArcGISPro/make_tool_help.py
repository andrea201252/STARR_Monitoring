# -*- coding: utf-8 -*-
"""
Writes the tooltip files STARR_SEMDB.<Tool>.pyt.xml from starr_tool_help.py and the fields of the
toolbox. Runs with any Python (arcpy is replaced by a stub):  python make_tool_help.py
"""
import importlib.util
import sys
import types
from importlib.machinery import SourceFileLoader
from pathlib import Path
from xml.sax.saxutils import escape

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from starr_tool_help import PARAM_HELP, TOOL_HELP  # noqa: E402


class _Parameter:
    def __init__(self, displayName=None, name=None, datatype=None, parameterType=None, direction=None,
                 multiValue=False, category=None, enabled=True):
        self.displayName, self.name, self.datatype = displayName, name, datatype
        self.parameterType, self.direction, self.multiValue = parameterType, direction, multiValue
        self.category, self.enabled, self.value, self.message = category, enabled, None, None
        self.filter = types.SimpleNamespace(type=None, list=[])
        self.altered = self.hasBeenValidated = False

    @property
    def valueAsText(self):
        return None if self.value is None else str(self.value)

    def setErrorMessage(self, text):
        self.message = ("ERROR", text)

    def setWarningMessage(self, text):
        self.message = ("WARNING", text)

    def clearMessage(self):
        self.message = None


def load_toolbox():
    """The toolbox module with arcpy stubbed (only the fields are needed)."""
    saved = sys.modules.get("arcpy")
    sys.modules["arcpy"] = types.SimpleNamespace(Parameter=_Parameter)
    try:
        loader = SourceFileLoader("starr_semdb_pyt", str(HERE / "STARR_SEMDB.pyt"))
        mod = importlib.util.module_from_spec(importlib.util.spec_from_loader("starr_semdb_pyt", loader))
        loader.exec_module(mod)
    finally:
        if saved is None:
            sys.modules.pop("arcpy", None)
        else:
            sys.modules["arcpy"] = saved
    return mod


def _rich(paragraphs):
    """ArcGIS stores the help text as escaped HTML."""
    html = "".join(f"<P><SPAN>{escape(t)}</SPAN></P>" for t in paragraphs)
    return escape(f'<DIV STYLE="text-align:Left;"><DIV>{html}</DIV></DIV>')


def tool_xml(tool):
    name = type(tool).__name__
    text = TOOL_HELP[name]
    q = lambda v: escape(str(v), {'"': "&quot;"})
    params = "".join(
        f'<param name="{p.name}" displayname="{q(p.displayName)}" type="{p.parameterType}" direction="{p.direction}" '
        f'datatype="{q(p.datatype)}" expression="{p.name if p.parameterType == "Required" else "{" + p.name + "}"}">'
        f"<dialogReference>{_rich([PARAM_HELP[p.name]])}</dialogReference>"
        f"<pythonReference>{_rich([PARAM_HELP[p.name]])}</pythonReference></param>\n"
        for p in tool.getParameterInfo())
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n<metadata xml:lang="en"><Esri><ArcGISFormat>1.0</ArcGISFormat>'
        "<SyncOnce>TRUE</SyncOnce></Esri>\n"
        f'<tool name="{name}" displayname="{q(tool.label)}" toolboxalias="STARR_SEMDB" xmlns="">\n'
        f"<parameters>\n{params}</parameters>\n"
        f"<summary>{_rich([text['summary']])}</summary>\n<usage>{_rich(text['usage'])}</usage>\n</tool>\n"
        f"<dataIdInfo><idCitation><resTitle>{q(tool.label)}</resTitle></idCitation>"
        f"<idAbs>{_rich([text['summary']])}</idAbs>"
        "<searchKeys><keyword>STARR</keyword><keyword>baseline</keyword></searchKeys></dataIdInfo>\n"
        "<distInfo><distributor><distorFormat><formatName>ArcToolbox Tool</formatName></distorFormat>"
        "</distributor></distInfo></metadata>\n")


def main(folder=HERE):
    out = []
    for cls in load_toolbox().Toolbox().tools:
        f = Path(folder) / f"STARR_SEMDB.{cls.__name__}.pyt.xml"
        f.write_text(tool_xml(cls()), encoding="utf-8", newline="\n")
        out.append(f)
    return out


if __name__ == "__main__":
    print(*main(), sep="\n")
