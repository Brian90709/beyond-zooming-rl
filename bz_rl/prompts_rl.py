"""Prompts for the RL pilot. Built from the beyond-zooming repo's src/prompts.py so that training and evaluation see
the same text: variant C1 is exactly the DeepEyes 'zoom' prompt, variant A adds a whole-image restore tool.

The pilot's restore tool takes no argument (the model only decides *when* to restore); its implementation is the
Restormer motion deblurrer applied to the whole image, so the description says what it does.
"""
import os
import sys

REPRO = os.environ.get("BZ_UPSTREAM") or os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "third_party", "beyond-zooming")
if REPRO not in sys.path:
    sys.path.insert(0, REPRO)
from src import prompts  # noqa: E402

RESTORE_TOOL_GLOBAL = ('{"type":"function","function":{"name":"image_restore_tool","description":"Deblur the whole '
                       'image when it is too blurry to answer the question (motion blur or camera shake). It returns '
                       'a sharpened version of the full image; later zoom-ins are taken from the restored image.",'
                       '"parameters":{"type":"object","properties":{},"required":[]}}}')

ENV_NAME = {"A": "bz_restore_toolbox", "C1": "bz_zoom_toolbox"}


def training_prompt(variant):
    """(system prompt, user suffix); the suffix is also what the tool response ends with."""
    if variant == "C1":
        return prompts.system_prompt([prompts.ZOOM_TOOL]), prompts.USER_PROMPT_V2
    if variant == "A":
        return prompts.system_prompt([prompts.ZOOM_TOOL, RESTORE_TOOL_GLOBAL]), prompts.USER_PROMPT_RESTORE
    raise ValueError(variant)


def question_text(question, options):
    return prompts.QUESTION_TMPL.format(question=question, options=prompts.format_options(options))
