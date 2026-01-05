"""LLM client utilities using LiteLLM."""

import os
import json
from typing import Dict, Any, Optional, List
import litellm
import logging

logger = logging.getLogger(__name__)


class LLMClient:
    """Unified LLM client using LiteLLM for multi-provider support."""

    def __init__(
        self,
        model: Optional[str] = None,
        temperature: float = 0.0,
        max_tokens: int = 2000,
        base_url: Optional[str] = None,
    ):
        """Initialize LLM client.

        Args:
            model: Model name (e.g., "ollama/mistral", "gpt-4")
            temperature: Sampling temperature
            max_tokens: Maximum tokens in response
            base_url: Base URL for Ollama or other providers
        """
        self.model = model or os.getenv("LITELLM_MODEL", "ollama/mistral")
        self.temperature = temperature
        self.max_tokens = max_tokens

        # Configure base URL for Ollama
        if "ollama" in self.model.lower():
            ollama_url = base_url or os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
            litellm.api_base = ollama_url
            logger.info(f"Using Ollama at {ollama_url}")

        logger.info(f"Initialized LLM client with model: {self.model}")

    def invoke(
        self,
        prompt: str,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        format: Optional[str] = None,
    ) -> str:
        """Invoke the LLM with a prompt.

        Args:
            prompt: The prompt text
            temperature: Override default temperature
            max_tokens: Override default max_tokens
            format: Response format ("json" for JSON mode)

        Returns:
            LLM response text
        """
        try:
            messages = [{"role": "user", "content": prompt}]

            params = {
                "model": self.model,
                "messages": messages,
                "temperature": temperature if temperature is not None else self.temperature,
                "max_tokens": max_tokens if max_tokens is not None else self.max_tokens,
            }

            # Add JSON mode if requested
            if format == "json":
                params["response_format"] = {"type": "json_object"}

            response = litellm.completion(**params)
            content = response.choices[0].message.content

            logger.debug(f"LLM response (length: {len(content)})")
            return content

        except Exception as e:
            logger.error(f"LLM invocation failed: {e}")
            raise

    def invoke_json(
        self,
        prompt: str,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Invoke the LLM and parse JSON response.

        Args:
            prompt: The prompt text (should request JSON format)
            temperature: Override default temperature
            max_tokens: Override default max_tokens

        Returns:
            Parsed JSON response as dictionary
        """
        try:
            # Try JSON mode first
            response_text = self.invoke(
                prompt, temperature=temperature, max_tokens=max_tokens, format="json"
            )
        except Exception as e:
            logger.warning(f"JSON mode failed, trying regular mode: {e}")
            # Fallback to regular mode
            response_text = self.invoke(
                prompt, temperature=temperature, max_tokens=max_tokens
            )

        # Parse JSON response
        try:
            # Clean up potential markdown code blocks
            if "```json" in response_text:
                response_text = response_text.split("```json")[1].split("```")[0].strip()
            elif "```" in response_text:
                response_text = response_text.split("```")[1].split("```")[0].strip()

            return json.loads(response_text)
        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse JSON response: {e}")
            logger.error(f"Response text: {response_text}")
            raise ValueError(f"Invalid JSON response from LLM: {e}")

    def batch_invoke(
        self, prompts: List[str], temperature: Optional[float] = None
    ) -> List[str]:
        """Invoke LLM with multiple prompts (sequentially).

        Args:
            prompts: List of prompt texts
            temperature: Override default temperature

        Returns:
            List of LLM responses
        """
        responses = []
        for i, prompt in enumerate(prompts):
            logger.debug(f"Processing prompt {i+1}/{len(prompts)}")
            response = self.invoke(prompt, temperature=temperature)
            responses.append(response)
        return responses

    def extract_entities(self, text: str, entity_types: List[str]) -> Dict[str, Any]:
        """Extract entities from text using LLM.

        Args:
            text: Input text
            entity_types: List of entity types to extract

        Returns:
            Dictionary with extracted entities
        """
        entity_types_str = ", ".join(entity_types)
        prompt = f"""Extract all named entities from the following text.
Identify: {entity_types_str}.

Text: {text}

Return a JSON object with format:
{{
  "entities": [
    {{"text": "entity name", "type": "ENTITY_TYPE", "context": "brief context"}}
  ]
}}"""

        return self.invoke_json(prompt)

    def extract_atomic_facts(
        self, text: str, max_facts: int = 10
    ) -> Dict[str, Any]:
        """Extract atomic facts from text using LLM.

        Args:
            text: Input text
            max_facts: Maximum number of facts to extract

        Returns:
            Dictionary with extracted atomic facts
        """
        prompt = f"""Extract atomic facts from the following text.
Atomic facts are the smallest indivisible units of information.
Extract up to {max_facts} atomic facts.

Text: {text}

Return a JSON object with format:
{{
  "atomic_facts": [
    {{
      "key_elements": ["Element1", "Element2"],
      "atomic_fact": "Element1 has relationship with Element2."
    }}
  ]
}}"""

        return self.invoke_json(prompt)

    def classify_complexity(self, question: str) -> str:
        """Classify question complexity.

        Args:
            question: User question

        Returns:
            "simple" or "complex"
        """
        prompt = f"""Analyze this question and classify its complexity:

Question: {question}

Criteria:
- SIMPLE: Single fact lookup, direct entity query (e.g., "What is X?", "Define Y")
- COMPLEX: Multi-hop reasoning, comparative analysis, causal relationships
  (e.g., "How does X relate to Y?", "What causes Z?", "Compare A and B")

Respond with ONLY a JSON object: {{"complexity": "simple"}} or {{"complexity": "complex"}}"""

        try:
            result = self.invoke_json(prompt)
            return result.get("complexity", "simple").lower()
        except Exception as e:
            logger.warning(f"Complexity classification failed: {e}, defaulting to simple")
            return "simple"

    def evaluate_retrieval(
        self, question: str, facts: List[Dict[str, Any]], hop_count: int, max_hops: int
    ) -> str:
        """Evaluate if retrieved facts are sufficient to answer question.

        Args:
            question: Original question
            facts: List of retrieved facts
            hop_count: Current hop count
            max_hops: Maximum allowed hops

        Returns:
            "sufficient", "hop_more", or "deepdive"
        """
        facts_text = "\n".join([f"- {fact.get('fact', fact)}" for fact in facts])

        prompt = f"""Original Question: {question}

Current Facts:
{facts_text}

Hop Count: {hop_count}/{max_hops}

Is the question answered?
1. 'sufficient': Answer is complete with current facts
2. 'hop_more': Need more related facts (continue traversal)
3. 'deepdive': Need a new line of questioning

Respond with ONLY a JSON object: {{"evaluation": "sufficient", "reasoning": "brief explanation"}}"""

        try:
            result = self.invoke_json(prompt)
            return result.get("evaluation", "sufficient").lower()
        except Exception as e:
            logger.warning(f"Evaluation failed: {e}, marking as sufficient")
            return "sufficient"

    def synthesize_answer(
        self, question: str, facts: List[Dict[str, Any]]
    ) -> str:
        """Synthesize final answer from gathered facts.

        Args:
            question: Original question
            facts: List of retrieved facts

        Returns:
            Synthesized answer
        """
        facts_text = "\n".join([f"- {fact.get('fact', fact)}" for fact in facts])

        prompt = f"""Question: {question}

Gathered Facts:
{facts_text}

Based on these facts, provide a comprehensive, direct answer to the question. Synthesize the information into a clear, confident response."""

        return self.invoke(prompt, temperature=0.3, max_tokens=3000)
