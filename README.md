# Persian Shopping Assistant for Digikala

A Persian-language shopping assistant built as the final team project of the **Quera AI Bootcamp**. It uses Digikala product data and customer reviews to help shoppers find products within a budget, compare options, and see the reviews behind an answer.

For example, a shopper can ask «تا سه میلیون تومن چه هدفونی برای تماس خوبه؟» to discover products, or «خریدارها درباره‌ی میکروفون این مدل چی گفتن؟» to ask about a specific product. These questions need different evidence. The first depends on product relevance and price. The second depends on what buyers actually reported.

## What the assistant can do

| Capability | How it works |
| --- | --- |
| Product discovery | Combines BM25 keyword search with embedding-based semantic search and checks constraints such as the shopper’s budget. |
| Product comparison | Compares selected products against the criteria the shopper cares about. |
| Review-based Q&A | Answers questions using customer reviews and shows the reviews that support the answer. |
| Feedback analysis | Gives store managers a way to explore customer feedback and identify recurring concerns. |

## Search evaluation

We evaluated the search component using **Precision@5**, the share of the first five results judged relevant to a query.

| Search configuration | Precision@5 |
| --- | ---: |
| Baseline search | ~29% |
| Full search pipeline | 60% |

On the team’s evaluation queries, the full pipeline returned **3 relevant products out of 5 on average**, an improvement of about **31 percentage points** over the baseline.

## Request routing and observability

**LangGraph** routes each request to the appropriate workflow for discovery, comparison, review-based Q&A, or manager analysis. **Langfuse** traces the route taken, the time spent at each step, and the model calls associated with the request.

One detail that mattered during testing was how we reported token usage. A request can finish without calling a model, and a model call can finish without returning usage data. We recorded the first case as **zero usage** and the second as **unknown**. This helped us interpret token and cost reports correctly.

## Explore the repository

| Entry point | What to explore |
| --- | --- |
| [Product discovery notebook](./Product_Discovery_Final.ipynb) | Hybrid retrieval and product recommendations |
| [Product comparison notebook](./Product_Comparison_Final.ipynb) | The workflow for comparing selected products |
| [Review assistant notebooks](./part2/notebooks/) | Data preparation and review-based question answering |
| [Natural language understanding](./nlu/) | Interpretation of Persian user requests |
| [Data preprocessing](./preprocess/) | Preparation of the project data |
| [Application](./digikala_app%20%281%29/) | The integrated shopping assistant |
| [Prompts](./prompts.py) | Prompt definitions used by the project |

## Acknowledgments

Built as a team project during the **Quera AI Bootcamp**. Special thanks to our mentor, **Melika Molaei**, for her guidance and to everyone on the team who contributed to the assistant.
