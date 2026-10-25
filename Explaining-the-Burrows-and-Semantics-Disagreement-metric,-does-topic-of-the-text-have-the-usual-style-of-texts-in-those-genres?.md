# Burrows and Semantics Disagreement

Explaining the Burrows and Semantics Disagreement metric, does topic of the text have the usual style of texts in those genres?

## The Basics

There are two basic things from a text we need to keep in mind before using this metric: 

* style - how does this text write?

* meaning (semantics) - what does this text say?

We compute style with Burrows Delta. It is a statistical method that analyzes the relative frequencies of the most frequent words (usually function words like the, of, to) across a reference corpus of texts, then we calculate distance between target texts and those of reference texts using these frequencies.

In Centroids, we compute matrices of Burrows Delta distances, every text gets a distance score against every other text. 

We compute meaning with a neural network model, such as _bge-small-en-v1.5_ and _all-minilm-l6-v2_. These models create an embedding based on the words of a text, that represent the semantics of the text. Like with Burrows Delta distances, we need to get distances between a text to another text, and we use cosine distance to calculate this. 

In the Burrows and Cosine disagreement metric, the two distance matrices are calculated, but how to get the actual disagreement? 

## Ranking and Pearson's R (and Spearman correlation)

The metric currently as of the middle of October 2026 (need to put date as these metrics can change for optimization purposes) uses this in a loop processing each text:

```
            style_ranks = rankdata(style_distances[row, peers], method='average')
            semantic_ranks = rankdata(
                semantic_distances[text_index, [valid[peer] for peer in peers]],
                method='average',
            )
            style_centered = style_ranks - style_ranks.mean()
            semantic_centered = semantic_ranks - semantic_ranks.mean()
            denominator = (
                np.linalg.norm(style_centered) * np.linalg.norm(semantic_centered)
            )
            rho = float(style_centered @ semantic_centered / denominator) if denominator else 0.0
            scores[texts[text_index]] = float(1.0 - rho)
```

The first part creates ranks, the logic goes like:

For this text, grab its style distance to every peer, and its semantic distance to every peer.

rankdata replaces each distance with its rank (1 = smallest distance, i.e., most similar; higher number = more different).

### Why ranks instead of raw values? 

Rank correlation (which is Spearman correlation instead of raw Pearson correlation) is more robust as it only cares about ordering, not exact magnitudes (like size of numbers, such as a big outlier or an average value). This means that outliers or extreme values have a minimal impact. It, importantly, successfully measures relationships where two variables move in the same relative direction at varying speeds, so it works well with stuff like exponential graphs. 

If more clarification is needed:

The question is really "is the peer that's most stylistically similar also the peer that's most semantically similar?" 
This is an ordering question where ranks are needed, not a magnitude question where averages are needed.

### Pearson Correlation

The standard Pearson correlation formula is applied to the ranks:

* Subtract each list's own mean (centering).

* Multiply the two centered lists element-by-element and sum (style_centered @ semantic_centered)

* Divide by the product of their lengths (norms).

Result ```rho``` is between -1 and +1:

* +1 → texts that are far in style are also far in meaning (they agree).

* -1 → texts far in style are close in meaning (they disagree).

* 0 → no relationship.

Because these are ranks, this is a Spearman correlation.

Using this ```rho```, the metric scores the final disagreement:

```
scores[texts[text_index]] = float(1.0 - rho)
```

* If style and meaning agree (rho near +1), score is near 0.

* If style and meaning disagree (rho near -1), score is near 2.

* Score near 1 = no relationship at all.




