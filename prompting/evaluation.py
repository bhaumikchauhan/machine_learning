"""The evaluation used by every lesson from lesson 2 on.

evaluate() was written in lesson 1 (exercise 1.2) and moved here unchanged, so later lessons
score prompts the same way.
"""
import time

import pandas as pd

import course


#Disasters are 43% of the training tweets, so the majority class is 0, and undecided goes to 0
def evaluate(template, df, parse=None, workers=8, **ask_kwargs):
    start = time.perf_counter()
    replies = course.ask_many([template.format(text=t) for t in df["text"]], workers=workers, **ask_kwargs)
    true_positives = 0
    true_negatives = 0
    false_positives = 0
    false_negatives = 0
    rows = []
    unparsed = 0
    cost = 0.
    for id, target, reply in zip(df["id"], df["target"], replies):
        cost += reply.cost
        pred = -1
        if parse is None:
            if reply.text.lower().startswith("yes"):
                pred = 1
                if target == 1:
                    true_positives += 1
                else:
                    false_positives += 1
            else:
                if not reply.text.lower().startswith('no'):
                    unparsed += 1
                pred = 0
                if target == 1:
                    false_negatives += 1
                else:
                    true_negatives += 1
        else:
            response = parse(reply.text)
            if response == 1:
                pred = 1
                if target == 1:
                    true_positives += 1
                else:
                    false_positives += 1
            else:
                if response is None:
                    unparsed += 1
                pred = 0
                if target == 1:
                    false_negatives += 1
                else:
                    true_negatives += 1
            

        rows.append({"id" : id,
                     "target": target,
                     "answer" : reply.text,
                     "pred": pred})
        #row = pd.DataFrame([{"id" : df["id"], "target": target, "answer" : reply.text, "pred": pred}])

    results = pd.DataFrame(rows)

    f1 = (2*true_positives)/((2*true_positives) + false_negatives + false_positives)
    seconds = time.perf_counter() - start
    print(f"Time taken: {seconds} seconds")
    print(f"Cost: {cost}")
    print(f"F1: {f1}")
    return {"f1" : f1, "unparsed": unparsed, "cost": cost, "seconds" : seconds, "results" : results}
