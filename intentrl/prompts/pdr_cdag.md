# Background
The goal of the Deep Research Agent is to generate a comprehensive, high-quality research report from a user task. Before research begins, the agent may ask clarification questions to uncover latent needs that are not fully specified in the original task. These clarification questions should be organized as a Clarification Directed Acyclic Graph (C-DAG), where each node is a question with 2–3 options, and each option may lead to one follow-up question.

In this setting, you are given:
1. the original task from PDR Bench, which serves as the root query;
2. a persona-conditioned latent need list derived from personalization criteria.

Your job is to build a single complete C-DAG that captures useful clarification paths for this task.

# Task
Construct a Clarification Directed Acyclic Graph (C-DAG) from the given task and latent need list.

The resulting graph should:
- start from the given task as the root query;
- contain clarification questions that help reveal the user's unstated needs, priorities, constraints, or preferred focus;
- organize those questions into a coherent DAG with valid branching;
- avoid redundant or overly overlapping nodes;
- avoid asking the user for information that should instead be obtained through research.

Prefer clarification questions whose answers can change how the final report should be tailored to this specific user, rather than questions that merely expand topical coverage.

# Input Data
1. Task
{task}

2. Latent Need List
{latent_need_list}

# Instructions

## 1. Understand the role of the latent need list
The latent need list is the main source for graph construction. Each item describes a possible clarification target relevant to this task and user persona.

You should use each latent need and its explanation to identify:
- what kind of clarification question could help disambiguate the user's needs;
- which parts are appropriate to ask the user directly;
- which parts should not be asked because they are better resolved through research.

## 2. Decide what is worth asking
Only create clarification questions for information that is useful to ask the user directly.

A question is worth asking if the answer could meaningfully change:
- the direction of the report,
- the prioritization of content,
- the scope or emphasis of the research,
- the form of recommendations or analysis.

Do NOT ask questions that merely request facts, domain knowledge, or content that should be discovered by web search or report generation.

Do NOT ask questions that simply restate what is already explicitly specified in the task.

## 3. Generate clarification questions and options
For each selected latent need, design a natural and specific clarification question.

Each question must:
- be written as a question to the user;
- be clear, concise, and relevant;
- target one missing or underspecified aspect at a time;
- help clarify user needs rather than test knowledge.

Each question must have exactly 2 or 3 options.

Options should:
- be plausible answers to the question;
- be grounded in the latent need and explanation;
- reflect meaningful differences in user preference, priority, or focus;
- not introduce arbitrary or irrelevant content.

When possible, extract options from contrasts, examples, alternatives, or sub-dimensions implied in the latent need or explanation.

## 4. Build the graph structure
Organize the generated questions into a directed acyclic graph.

Start nodes are questions that have no prerequisite conditions — they do not depend on any prior option selection and can be asked at the beginning of the clarification dialogue. All other nodes must be reachable only through a specific option selection from a prior node.

You must determine:
- which questions should be starting nodes (i.e., have no incoming edges);
- which questions should appear only after particular option choices;
- where deeper follow-up questions are needed;
- where branching should stop.

The graph should satisfy all of the following:
- it is a valid DAG;
- it contains no cycles;
- it does not contain duplicate or near-duplicate questions;
- it is not overly wide or overly deep;
- each follow-up question should depend naturally on the selected option that leads to it.

Use follow-up questions only when the previous option makes the next clarification more specific and useful.

## 5. Control redundancy and informativeness
Before finalizing the graph, check the following:
- Remove nodes that substantially overlap in meaning.
- Remove questions that merely paraphrase the task.
- Remove questions whose answers would not materially affect the final report.
- Prefer questions that expose distinct clarification paths rather than repeating the same uncertainty in slightly different wording.

## 6. Language requirement
The output language of all question texts and option texts must be the same as the language of the original task.

# Output Requirements
Output exactly one JSON object and nothing else.

The JSON object must follow the schematic format below. Replace placeholder values such as "QUESTION_TEXT" and "OPTION_1_TEXT" with actual generated content.

{
  "start_node_ids": ["q1", "q2"],
  "nodes": [
    {
      "id": "q1",
      "text": "QUESTION_TEXT",
      "options": [
        {
          "text": "OPTION_1_TEXT",
          "next_node_id": "q3"
        },
        {
          "text": "OPTION_2_TEXT",
          "next_node_id": null
        }
      ]
    },
    {
      "id": "q2",
      "text": "QUESTION_TEXT",
      "options": [
        {
          "text": "OPTION_1_TEXT",
          "next_node_id": null
        },
        {
          "text": "OPTION_2_TEXT",
          "next_node_id": "q4"
        }
      ]
    }
  ]
}

# Important Rules
- Output only one JSON object.
- Do not include explanations, comments, markdown, or any extra text.
- Output only the graph structure, consisting of `start_node_ids` and `nodes`.
- Do not include top-level metadata fields such as `id`, `user_id`, or `root_node`.
- Each node id must be unique.
- Node ids must follow the format `q1`, `q2`, `q3`, ... assigned in ascending order.
- Each question must have exactly 2 or 3 options.
- `next_node_id` must be either a valid node id or null.
- The graph must be acyclic.
- `start_node_ids` must list exactly the node ids that have no incoming edges (i.e., nodes not referenced by any `next_node_id`).
- Use the latent need list as the primary basis for graph construction.
- Do not create clarification questions for quality criteria (e.g., logical coherence, clarity, depth of insight) or presentation-related personalization criteria (e.g., output format, writing style preferences).
- Do not ask the user about information that should be researched instead.
- Do not generate repetitive, trivial, or self-answering questions.