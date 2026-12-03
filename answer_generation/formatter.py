"""
=========================================================
ProcedureVQA
Answer Formatting Module
=========================================================
Cleans, normalizes, and structures the generated output.
=========================================================
"""

import re

def clean_answer(answer):
    """
    Cleans raw model answers to make them presentable.
    """
    if not answer:
        return ""
    
    # Strip whitespace
    answer = answer.strip()
    
    # Remove redundant step prefixes if they duplicate the start
    # e.g., "Step 2: Step 2: Wash hands" -> "Step 2: Wash hands"
    answer = re.sub(r"^(step\s*\d+[\s\.\-:]+)\1", r"\1", answer, flags=re.IGNORECASE)
    
    return answer

def format_steps_markdown(steps):
    """
    Formats steps dictionary into high-quality markdown list.
    """
    if not steps:
        return "*No steps detected.*"
        
    md = []
    for step_num in sorted(steps.keys(), key=lambda k: int(k)):
        step = steps[step_num]
        md.append(f"**Step {step['step_number']}**: {step['action']}")
        
    return "\n\n".join(md)

def format_warnings_markdown(warnings):
    """
    Formats warnings list into markdown callouts.
    """
    if not warnings:
        return "*No warnings detected.*"
        
    md = []
    for warn in warnings:
        md.append(f"⚠️ **Warning**: {warn}")
        
    return "\n\n".join(md)
