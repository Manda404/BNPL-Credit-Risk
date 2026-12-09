"""What every agent shares: tool interface, audit log, versioned prompts, Claude client."""

from bnpl_credit_risk.agent.audit import AuditContext, record_tool_call
from bnpl_credit_risk.agent.llm import Answer, ask
from bnpl_credit_risk.agent.prompts import Prompt, load_prompt
from bnpl_credit_risk.agent.tools import Tool, ToolResult, run_tool

__all__ = [
    "Answer",
    "AuditContext",
    "Prompt",
    "Tool",
    "ToolResult",
    "ask",
    "load_prompt",
    "record_tool_call",
    "run_tool",
]
