"""
Cognition Processor

This is where the "cognitive" magic happens. The processor:
1. Takes raw text input
2. Extracts semantic intent (what does this MEAN?)
3. Classifies memory type (belief, intent, fact, etc.)
4. Generates a compressed summary for embedding

The key insight: we don't embed raw text. We embed the LLM's
INTERPRETATION of that text. This is analogous to how human
memory doesn't store verbatim transcripts, but rather gists
colored by understanding and context.

For production, implement OpenAICognitionProcessor or similar.
The MockCognitionProcessor provides rule-based classification
for testing without LLM dependencies.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional
import re

from mnemosyne.core.memory import MemoryType


@dataclass
class ProcessedMemory:
    """
    Output of cognition processing.
    
    This intermediate representation captures what the LLM
    "understood" about the raw input before it becomes a Memory.
    """
    
    # The distilled semantic content (what to embed)
    compressed_summary: str
    
    # Classification of memory type
    memory_type: MemoryType
    
    # Extracted confidence (how certain is this information?)
    confidence: float
    
    # Optional extracted tags
    tags: list


class CognitionProcessor(ABC):
    """
    Abstract base class for cognition processors.
    
    Cognition is the interpretation layer between raw input
    and structured memory. Implementations typically use an LLM.
    """
    
    @abstractmethod
    def process(
        self,
        raw_text: str,
        context: Optional[str] = None
    ) -> ProcessedMemory:
        """
        Process raw text into structured memory components.
        
        Args:
            raw_text: The raw input text
            context: Optional context about the source/situation
            
        Returns:
            ProcessedMemory with extracted components
        """
        pass


class MockCognitionProcessor(CognitionProcessor):
    """
    Rule-based cognition processor for testing.
    
    Uses keyword matching and heuristics to classify memories.
    Replace with LLM-based processor for production.
    """
    
    # Keywords that suggest different memory types
    TYPE_KEYWORDS = {
        MemoryType.BELIEF: [
            "believe", "think", "feel that", "seems like",
            "in my opinion", "i think", "probably",
        ],
        MemoryType.INTENT: [
            "want to", "going to", "plan to", "will",
            "intend", "goal", "trying to", "need to",
        ],
        MemoryType.OPEN_LOOP: [
            "?", "wonder", "should i", "what if",
            "not sure", "question", "pending", "todo",
        ],
        MemoryType.FACT: [
            "is", "are", "was", "the", "there are",
            "located", "defined as", "means",
        ],
        MemoryType.PREFERENCE: [
            "prefer", "like", "love", "hate", "dislike",
            "favorite", "always", "never", "enjoy",
        ],
        MemoryType.ACTION: [
            "did", "done", "completed", "finished",
            "started", "created", "made", "ran",
        ],
    }
    
    # Words that reduce confidence
    UNCERTAINTY_MARKERS = [
        "maybe", "perhaps", "might", "could", "possibly",
        "not sure", "uncertain", "i think",
    ]
    
    # Words that increase confidence
    CERTAINTY_MARKERS = [
        "definitely", "certainly", "always", "never",
        "fact", "confirmed", "verified", "known",
    ]
    
    def process(
        self,
        raw_text: str,
        context: Optional[str] = None
    ) -> ProcessedMemory:
        """
        Process text using rule-based heuristics.
        
        This is a simplified mock. Real implementation would:
        1. Call LLM with structured prompt
        2. Parse JSON response
        3. Validate outputs
        """
        text_lower = raw_text.lower()
        
        # Classify memory type
        memory_type = self._classify_type(text_lower)
        
        # Extract confidence
        confidence = self._estimate_confidence(text_lower)
        
        # Generate compressed summary
        # In reality, this would be LLM-generated
        compressed = self._compress(raw_text)
        
        # Extract tags
        tags = self._extract_tags(text_lower)
        
        return ProcessedMemory(
            compressed_summary=compressed,
            memory_type=memory_type,
            confidence=confidence,
            tags=tags,
        )
    
    def _classify_type(self, text: str) -> MemoryType:
        """Classify memory type based on keywords."""
        scores = {}
        
        for mtype, keywords in self.TYPE_KEYWORDS.items():
            score = sum(1 for kw in keywords if kw in text)
            scores[mtype] = score
        
        # Default to FACT if no clear signal
        if max(scores.values()) == 0:
            return MemoryType.FACT
        
        return max(scores, key=scores.get)
    
    def _estimate_confidence(self, text: str) -> float:
        """Estimate confidence based on certainty markers."""
        base_confidence = 0.75
        
        # Reduce for uncertainty
        uncertainty_hits = sum(
            1 for marker in self.UNCERTAINTY_MARKERS
            if marker in text
        )
        
        # Increase for certainty
        certainty_hits = sum(
            1 for marker in self.CERTAINTY_MARKERS
            if marker in text
        )
        
        confidence = base_confidence - (uncertainty_hits * 0.1) + (certainty_hits * 0.1)
        return max(0.1, min(1.0, confidence))
    
    def _compress(self, text: str) -> str:
        """
        Create a compressed summary.
        
        Mock implementation just cleans up the text.
        Real implementation would use LLM summarization.
        """
        # Remove filler words and clean up
        text = text.strip()
        
        # Remove common filler phrases
        fillers = [
            "i think that", "it seems like", "basically",
            "you know", "i mean", "kind of", "sort of",
        ]
        compressed = text.lower()
        for filler in fillers:
            compressed = compressed.replace(filler, "")
        
        # Clean up whitespace
        compressed = " ".join(compressed.split())
        
        # Capitalize first letter
        if compressed:
            compressed = compressed[0].upper() + compressed[1:]
        
        return compressed
    
    def _extract_tags(self, text: str) -> list:
        """Extract potential tags from text."""
        tags = []
        
        # Extract hashtags if present
        hashtags = re.findall(r'#(\w+)', text)
        tags.extend(hashtags)
        
        # Add type-based tag
        # (will be added by caller based on memory_type)
        
        return tags


class OpenAICognitionProcessor(CognitionProcessor):
    """
    LLM-based cognition processor using OpenAI API.
    
    This is what you'd use in production. Requires:
        pip install openai
    
    Set OPENAI_API_KEY environment variable.
    """
    
    SYSTEM_PROMPT = """You are a cognitive memory processor. Your job is to:
1. Extract the semantic INTENT from the user's input
2. Classify the memory type (belief, intent, open_loop, fact, preference, action)
3. Compress the input to its essential meaning
4. Estimate confidence in this information (0-1)

Memory Types:
- belief: Something the person believes or thinks is true
- intent: A goal, plan, or intention
- open_loop: A question, uncertainty, or pending item
- fact: Objective factual information
- preference: A like, dislike, or preference
- action: Something that was done or happened

Respond in JSON format:
{
    "compressed_summary": "the essential meaning in 1-2 sentences",
    "memory_type": "one of the types above",
    "confidence": 0.0-1.0,
    "tags": ["relevant", "tags"]
}"""
    
    def __init__(self, model: str = "gpt-4o-mini"):
        """
        Initialize with OpenAI client.
        
        Args:
            model: OpenAI model to use
        """
        try:
            from openai import OpenAI
        except ImportError:
            raise ImportError(
                "openai required. Install with: pip install openai"
            )
        
        import os
        if not os.environ.get("OPENAI_API_KEY"):
            raise ValueError("OPENAI_API_KEY environment variable required")
        
        self._client = OpenAI()
        self._model = model
    
    def process(
        self,
        raw_text: str,
        context: Optional[str] = None
    ) -> ProcessedMemory:
        """Process text using OpenAI."""
        import json
        
        user_prompt = f"Process this memory:\n\n{raw_text}"
        if context:
            user_prompt += f"\n\nContext: {context}"
        
        response = self._client.chat.completions.create(
            model=self._model,
            messages=[
                {"role": "system", "content": self.SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            response_format={"type": "json_object"},
            temperature=0.3,  # Low temperature for consistency
        )
        
        result = json.loads(response.choices[0].message.content)
        
        return ProcessedMemory(
            compressed_summary=result["compressed_summary"],
            memory_type=MemoryType(result["memory_type"]),
            confidence=float(result["confidence"]),
            tags=result.get("tags", []),
        )


class GroqCognitionProcessor(CognitionProcessor):
    """
    LLM-based cognition processor using Groq API.
    
    Fastest cognition path using Groq's LPU. Requires:
        pip install groq
    
    Set GROQ_API_KEY environment variable.
    """
    
    SYSTEM_PROMPT = """You are a cognitive memory processor. Your job is to:
1. Extract the semantic INTENT from the user's input
2. Classify the memory type (belief, intent, open_loop, fact, preference, action)
3. Compress the input to its essential meaning
4. Estimate confidence in this information (0-1)

Memory Types:
- belief: Something the person believes or thinks is true
- intent: A goal, plan, or intention
- open_loop: A question, uncertainty, or pending item
- fact: Objective factual information
- preference: A like, dislike, or preference
- action: Something that was done or happened

Respond in JSON format:
{
    "compressed_summary": "the essential meaning in 1-2 sentences",
    "memory_type": "one of the types above",
    "confidence": 0.0-1.0,
    "tags": ["relevant", "tags"]
}"""
    
    def __init__(self, model: str = "llama-3.3-70b-versatile"):
        """
        Initialize with Groq client.
        
        Args:
            model: Groq model to use
        """
        try:
            from groq import Groq
        except ImportError:
            raise ImportError(
                "groq required. Install with: pip install groq"
            )
        
        import os
        if not os.environ.get("GROQ_API_KEY"):
            raise ValueError("GROQ_API_KEY environment variable required")
        
        self._client = Groq()
        self._model = model
    
    def process(
        self,
        raw_text: str,
        context: Optional[str] = None
    ) -> ProcessedMemory:
        """Process text using Groq."""
        import json
        
        user_prompt = f"Process this memory:\n\n{raw_text}"
        if context:
            user_prompt += f"\n\nContext: {context}"
        
        response = self._client.chat.completions.create(
            model=self._model,
            messages=[
                {"role": "system", "content": self.SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            response_format={"type": "json_object"},
            temperature=0.1,  # Lower for stability on smaller models
        )
        
        result = json.loads(response.choices[0].message.content)
        
        return ProcessedMemory(
            compressed_summary=result["compressed_summary"],
            memory_type=MemoryType(result["memory_type"]),
            confidence=float(result["confidence"]),
            tags=result.get("tags", []),
        )
