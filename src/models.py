from pydantic import BaseModel
from enum import Enum


class ValueType(str, Enum):
    number = "number"
    string = "string"
    boolean = "boolean"


class ParamDef(BaseModel):
    type: ValueType


class ReturnDef(BaseModel):
    type: ValueType


class FunctionDef(BaseModel):
    name: str
    description: str
    parameters: dict[str, ParamDef]
    returns: ReturnDef


class PromptDef(BaseModel):
    prompt: str
