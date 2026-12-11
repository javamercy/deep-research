"""Cross-workflow LangGraph state channel and reducer type aliases.

`ValidatedResearchPlan` uses `ValidatedLastValue` so JSON dicts arriving from
Studio/HTTP inputs, state edits, or checkpoints are coerced into `ResearchPlan`
before storage. `CompressedResearches` uses `operator.add` so successive
researcher outputs append across supervisor iterations and parent graph handoffs.
"""

import operator
from typing import Annotated

from deep_research.channels import ValidatedLastValue
from deep_research.schemas.research_plan import ResearchPlan

ValidatedResearchPlan = Annotated[ResearchPlan, ValidatedLastValue]
CompressedResearches = Annotated[list[tuple[str, str]], operator.add]
