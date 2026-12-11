"""Pydantic models for function schemas and prompts."""

from enum import Enum

from pydantic import BaseModel


class ValueType(str, Enum):
    """Supported JSON value types for function parameters."""

    number = "number"
    integer = "integer"
    string = "string"
    str = "str"
    boolean = "boolean"


class ParamDef(BaseModel):
    """Schema definition for a function parameter."""

    type: ValueType


class ReturnDef(BaseModel):
    """Schema definition for a function return value."""

    type: ValueType


class FunctionDef(BaseModel):
    """Definition of an available function."""

    name: str
    description: str
    parameters: dict[str, ParamDef]
    returns: ReturnDef


class PromptDef(BaseModel):
    """Input prompt item."""

    prompt: str
