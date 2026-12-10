
# LLM Gateway - Routing Dataset Annotation Guide

## Objective

Build a dataset for two independent predictions:

1. Task category identification.
2. Task complexity classification.

## Task Categories

- general_knowledge
- coding
- debugging
- mathematics
- logical_reasoning
- creative_writing
- research
- data_analysis
- technical_design
- troubleshooting
- planning
- text_transformation
- professional_tasks
- multi_stage_workflow
- other
- unknown

Each prompt must have one primary category.
Secondary categories are optional.

## Complexity Labels

### Level 1: simple
- Direct factual answers.
- Basic explanations.
- Simple calculations.
- Short text transformations.
- Minimal reasoning.

### Level 2: moderate
- Standard coding tasks.
- Several connected steps.
- Ordinary comparisons.
- Structured writing.
- Basic troubleshooting.

### Level 3: complex
- Significant reasoning.
- Multiple constraints.
- Complicated debugging.
- Detailed technical analysis.
- Substantial planning.

### Level 4: advanced
- Extensive multi-stage workflows.
- Interdependent operations.
- Complex system architecture.
- Deep research and synthesis.
- Extensive verification and optimization.

## Additional Attributes

reasoning_required:
- low
- medium
- high

steps_required:
- single
- few
- multiple

context_dependency:
- none
- some
- high

confidence:
- high
- medium
- low

## Annotation Rules

1. Evaluate the requested work, not keywords.
2. Prompt length does not determine complexity.
3. Technical terminology does not determine complexity.
4. Consider reasoning and dependent operations.
5. Consider constraints and verification requirements.
6. Identify context dependencies.
7. Use unknown for insufficient information.
8. Use other for unsupported task categories.
9. Do not force ambiguous prompts into confident labels.
10. Record a short explanation for every complexity label.

## Dataset Split

Training/reference: 1400
Validation: 300
Testing: 300

Total: 2000

Keep near-duplicate prompts out of different splits.
Never use the test set to tune the classifier.
