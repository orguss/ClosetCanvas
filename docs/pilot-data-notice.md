# Pilot data notice

Shown to testers before they start.

## What the app does with your ranks

- Your rankings and the slates you see are kept only for this session. The app stores
  them on the host machine, in `data/local/sessions/`.
- Stop deletes everything about the session. Stopping the local server deletes it too,
  and so does starting the server again.
- The app keeps no account, no name, no contact details and no saved profile.
- Before the first slate, you choose Men, Women, or Prefer not to say. This limits your
  session's slates to that section. The answer is kept only in the session and is deleted
  with it. It is not written to the evaluation log.
- You then pick 3 of 9 products. Your picks are kept only in the session.
- If you answer the survey, the score and the arm you were tested under are kept. The
  survey has no link to your session.

## What the anonymized evaluation log holds

The log is `data/local/evaluation/rounds.jsonl` and `surveys.jsonl`. For each ranked round it
holds:

- a keyed hash of the session ID (the key lives only in server memory and is lost on restart)
- the arm, the policy name and version
- the round number, the products shown and their ranking
- the model's predicted scores, whether the slate was unchanged, the pool size and the repeat count
- a hash of the model state and a timestamp

It does not hold names, contact details, free text, the section you chose, or your onboarding picks.

## Catalog data

Product titles and categories come from the Amazon Reviews 2023 dataset (product metadata),
cached on the host. Product images are served from the host when the operator has downloaded
them (`scripts/cache_images.py`); otherwise your browser loads them from the image host
(Amazon's CDN), which then sees your IP address. The dataset terms are not reproduced in this
repository. Before the pilot, confirm that the terms allow this use; the project owner has
stated that the data is open-source and may be used for this project.

## Your choices

You may skip the survey. You may stop at any time. You may ask the operator to delete the
evaluation log (the operator should check with the protocol before doing this, since the
analysis depends on it).

Each ranked round also records how the slate was shown (model or shuffled order) and the
serving temperature. Neither identifies anyone.
