# Data notice

Shown to testers before they start.

## What the app stores

The app stores each session in its database:

- the section you chose (Men, Women, or none) and the 3 products you picked at the start
- the products it showed you, in what order, how you ranked them, and when
- what it learned from your rankings: a set of numbers that describes your taste
- your survey score, if you gave one
- which version of the recommender you were shown

It has no account, name or contact details. The server's request logs hold a keyed hash of
the session ID, and the key is lost when the server restarts.

## How long it is kept

A session is kept until you delete it. Pressing Stop ends the session and keeps it. "Delete
my rankings", on the page after Stop, removes everything listed above. If you have left that
page, ask the operator to delete the session.

## Catalog data

Product titles, categories and photos come from the Amazon Reviews 2023 dataset and are served
from the host. The dataset terms are not reproduced in this repository. Before the pilot,
confirm that the terms allow this use; the project owner has stated that the data is
open-source and may be used for this project.

## Your choices

You may skip the survey. You may stop at any time.
