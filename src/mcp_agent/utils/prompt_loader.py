"""
Prompt Loader Utility
--------------------
Utilities for loading agent prompts from external files.
"""

import os
from pathlib import Path
from typing import Dict


def load_prompt(prompt_name: str) -> str:
    """Load a prompt from a text file.
    
    Args:
        prompt_name: Name of the prompt file (without .txt extension)
    
    Returns:
        The prompt content as a string
    
    Raises:
        FileNotFoundError: If the prompt file doesn't exist
    """
    # Get the directory where this module is located
    current_dir = Path(__file__).parent.parent
    prompt_file = current_dir / "prompts" / f"{prompt_name}.txt"
    
    if not prompt_file.exists():
        raise FileNotFoundError(f"Prompt file not found: {prompt_file}")
    
    with open(prompt_file, 'r', encoding='utf-8') as f:
        return f.read().strip()


def load_all_prompts() -> Dict[str, str]:
    """Load all available prompts.
    
    Returns:
        Dictionary mapping prompt names to their content
    """
    current_dir = Path(__file__).parent.parent
    prompts_dir = current_dir / "prompts"
    
    prompts = {}
    
    if prompts_dir.exists():
        for prompt_file in prompts_dir.glob("*.txt"):
            prompt_name = prompt_file.stem
            prompts[prompt_name] = load_prompt(prompt_name)
    
    return prompts


def get_available_prompts() -> list:
    """Get list of available prompt names.
    
    Returns:
        List of available prompt names (without .txt extension)
    """
    current_dir = Path(__file__).parent.parent
    prompts_dir = current_dir / "prompts"
    
    if not prompts_dir.exists():
        return []
    
    return [f.stem for f in prompts_dir.glob("*.txt")] 
