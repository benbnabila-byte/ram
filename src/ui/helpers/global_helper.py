import uuid


def get_unique_string() -> str:
    return str(uuid.uuid4())


label_style_hidden = {"display": "none"}
label_style_visible: dict[str, str] = {}
nav_on = {"pointerEvents": "auto"}
nav_off = {"pointerEvents": "none"}
