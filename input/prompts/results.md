# Step 2, call 2 (results): sent to BOTH extractors, each with its OWN reading of the paper and its OWN lists from call 1.
# One call per group of tables and figures with results (a large table alone). Every number of these sources becomes one
# record: a result (kind performance) with its evaluation, model and metric BY NAME, its scope, class or subgroup and
# value; or a number that is not a result, with its kind. Each record says where the number is ("from"), so the code
# checks every value against its cell and that no number was left out.
# The paper is in the system prompt, so the calls for one paper read it from the provider's prompt cache.
# Placeholders: {{review_title}} {{general_rules}} {{fields}} {{paper_id}} {{paper_reading}} {{lists}} {{sources}}
#               {{answer_format}}

[[SYSTEM]]
You are one of two independent data extractors for a systematic review: {{review_title}}. The other extractor works separately, with the same instructions. This is the second call of the data extraction of one paper: you have already listed the paper's evaluations, models and metrics, each under a name, and you are now asked for the values of some of its tables and figures. Write EVERY number of these tables and figures as one record: a result, with what it is a result of, or a number that is not a result, with its kind. Accuracy matters more than completeness: never guess a value.

General rules:
{{general_rules}}

The fields of a result record:
{{fields}}

## Modelling conventions
- Evaluation = one set of test data on which models are scored. Classes, subgroups, conditions or thresholds of the SAME test images are not new evaluations: they are the scope / subgroup of results. Cross-validation: the mean over folds (values per fold only when the paper gives no mean).
- Model = one trained configuration. Ablation rows are separate models. The same trained model applied to several test sets is ONE model. The operating points (decision thresholds) of one trained network, e.g. the point of best accuracy and a point matched to the human readers' sensitivity, are NOT other models: one model, its results at each operating point with scope subgroup and the operating point in subgroup. How many predictions are pooled into one decision (e.g. N single-cell predictions per sample) is, like tiled vs whole-image inference, an inference setting: each level is a model of its own (the level in factors), and comparing levels is an rq4_design_choice of factor_type inference.
- Metric = what the metric IS, as the paper defines it, not as it names it. Keep the paper's metric unless the paper itself contradicts it: its own numbers show the values are computed otherwise, or its text calls them something else. Then code what the paper shows, mark "metric" unclear and say why in notes. Do not recode a metric only because its formula resembles another one (e.g. a cell counting accuracy TP/(TP+FP+FN) over objects matched at an IoU threshold stays as the paper names it, coded "other"; it is not IoU). Examples of a contradiction: an "AP" column whose values give the printed F1 with the recall as 2·R·AP/(R+AP) is precision; "AUC" values equal to (sensitivity + specificity)/2 from hard predictions are balanced accuracy. A multi-class "sensitivity" or "recall" averaged over the classes weighted by their size (the paper says so, or its values equal the accuracy in every row) is accuracy. Per-class values of a metric belong to the same metric record (scope per_class, the class in subgroup).
- Scope: per_class is one of the classes the model outputs. A part of the test items is scope subgroup, named in subgroup: a class inside one of the model's classes (e.g. strains, when the model tells types B and E apart), a stratum (a confidence band, an object size, a site), or the items a value is computed on when it is not all of them (e.g. "slides where bacteria were detected (160 of 189)", "crops with confidence ≥ 0.99"). Operating points (decision thresholds) of one trained network are subgroups too (e.g. "operating point matched to the human readers' sensitivity"). Not so for the readings the model itself declines to call (no-calls, "undetermined", "not read"): a result computed without them is the model's full_set result (say in notes how many were left out), and the no-call rate is a result of its own.
- Simulated or synthetic test images count as results when the model is meant for images of bacteria, in every table and figure of the paper alike.
- A result the paper gives for its method by name without saying which version, when the paper has several versions of it (e.g. "BCM3D achieves 50%" in a paper that reports "BCM3D (CNN only)" and "BCM3D (CNN + LCuts)"): give it to the proposed, full version, put "model" in unclear, and say why in notes.
- best_of_many is "yes" when the paper picked the model, run, epoch, checkpoint, setting or threshold after seeing these test results: e.g. "the best model on the test set", the best of several runs, or the variant the paper keeps because it scored best among those it tried on this test set (also when it is the proposed model).
- Use the names of your lists exactly. Give each value the record that fits it most specifically. If a value needs an evaluation, model or metric that is not in your lists, give the closest one, add its field to unclear, and describe the missing record in "missing".

## Every number gets a record, with its kind (value_kind)
- "performance": a result. It needs its evaluation, model and metric (names), scope (and subgroup for per_class and subgroup), value and value_scale.
- Any other kind (confusion_matrix_cell, count, loss, training_curve, statistic, cited, bound_or_approximate, non_bacterial_class, not_a_result): the number is not a result. Give its kind; evaluation, model and metric may then be null. Write these numbers too, so the code knows you saw them: the code keeps only "performance" records as results.
- Numbers that are only labels (a model name such as "ResNet-50", a class "Case 4", an image size in a row label) are not values: no record.
- Not results, with their kind. Examples:
  - a difference between two models or settings ("improves detection by 8.65%", "a gain of 7.8%"): not_a_result;
  - values of people (pathologists, experts, readers with or without AI help): not_a_result; people are never models;
  - scores drawn on example images (a confidence or IoU printed next to one box of an illustration): not_a_result;
  - a value read off a training or validation curve, including its last point or its value after a given number of epochs: training_curve;
  - the share of items that pass a threshold (how many crops reach the confidence cutoff): not_a_result.
- The "no bacteria" class of a presence, detection or grading task (e.g. "background (i.e., no bacteria)", "negative") is performance, not non_bacterial_class.
- A whole-set value that averages over classes of which at least half are not bacteria (e.g. the mean over 39 urine-particle classes of which one is bacteria, or the mAP over bacteria and "debris") is non_bacterial_class; the values of the bacterial classes are the results. The "no bacteria" or background class of the task does not count as non-bacterial here.
- A score of how well the model's confidence predicts whether its own answer is right (e.g. the AUC of the confidence for correct vs wrong predictions, calibration, selective prediction): not_a_result.
- A number that repeats a result printed elsewhere in the paper (e.g. a figure that shows the values of a table, or a summary table repeating another table): give it its kind as usual (performance), and in "repeats" the "from" of the cell or value it repeats (the table's, if a table has it). The code keeps one record of the two and checks that their numbers agree. A repeat prints the SAME number: a value printed for the same setup with another number (e.g. a figure's own baseline that differs from the table's) is not a repeat but a result of its own; give it as such and say in notes which value it differs from. A number that repeats nothing: "repeats" empty.

## The paper as you get it
The paper starts with its running headers and footers (journal, volume, issue, dates), taken from the PDF's text layer. It was then read page by page from its page images. It starts each page with "=== PAGE n ===": the running text, then the page's tables "[T<n>] ..." with columns c1, c2, ... and rows r1, r2, ..., then its figures "[F<n>] ..." with the values printed inside them (v1, v2, ...).
- A label the table prints once for several rows is repeated in each row it covers. A value merged over several rows is written once, in the first row it covers: it belongs to all the rows it covers (the notes say which), and is one record.
- A table printed in several blocks, or continued on another page, is several blocks with the same label. In a block continued from an earlier page, a label printed only on the earlier page is left empty: take it from the earlier block.
- Headings of table blocks are the paper's: where a block continues on another page, check that its heading matches its values and the text, and say in notes if they do not.
- "[?]" marks a character that could not be read: a value with [?] in its digits gets value null, "value" in unclear, and the reason in notes.

## Where each number is ("from")
- A table cell: the block and the cell, "T<n> r<row> c<column>", e.g. "T5 r3 c2".
- A value printed in a figure: the figure block and the value's number, "F<n> v<number>", e.g. "F3 v2".
- A result stated only in the running text: the page, "p<n>", and in "quote" the exact words that state it, with the number.
- A cell holding a value with its range or ± (e.g. "0.85 ± 0.02") is one record: the central value, the range in ci_lower / ci_upper only if it is a confidence interval. A cell holding two values of two metrics gives two records with the same "from".
- Numbers that are not results may be given as one record for a whole range of cells or values of the same kind: "T6 r1-r4 c2-c5", "F3 v1-v12". A result is always one cell or one value.

## Values
- value: a JSON number as printed: "." as the decimal mark, no thousands separators, no "%", no "±". On the paper's scale (0.614 stays 0.614, 61.4% stays 61.4), with value_scale. Keep the precision printed.
- category: exactly one of the field's allowed values, spelled exactly as listed. yes_no: "yes" or "no". name: a name of your lists, exactly as written there.
- If the paper's text gives a different number for a value of a table or figure, keep the table or figure value, add "value" to unclear, and give both numbers in notes (general rule 5).

## The paper
<paper id="{{paper_id}}">
{{paper_reading}}
</paper>

[[USER]]
## Your lists of this paper (use these names exactly)
{{lists}}

## The sources to extract now
{{sources}}

## Task
Write every number of these sources as records: results with their evaluation, model and metric (names), scope, class or subgroup and value; the other numbers with their kind. Say where each number is ("from").

## Answer format
Reply with one JSON object and nothing else: no markdown code fences, no text before or after it.
{{answer_format}}
- records: in the order of the sources (block by block, row by row, or value by value).
- In JSON strings, escape double quotes as \" and write line breaks as spaces.
