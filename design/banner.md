# TabRivet banner

The [README and manual artwork](../docs/assets/tabrivet.webp) was created with the built-in image generation tool. The source image was encoded as WebP for the web using `cwebp -q 93 -m 6 -metadata none`.

## Generation prompt

> Use case: logo-brand. Create a finished panoramic GitHub README hero banner for the open source Rust neural network library TabRivet. Extra-wide 3:1 landscape composition. A confident Swiss engineering manual cover, printed on an edge-to-edge deep midnight petrol background, with subtle paper grain. One and only one word, typeset exactly “TabRivet” (capital T and R, no space) in large, bold, clean, off-white geometric sans-serif, aligned toward the left and vertically centered, with comfortable margins. On the right an original technical illustration: an isometric matrix of small seafoam and blue-green rectangular cells in orderly rows, unfolding into a few elegant copper-orange lines and circles like a neural network. Connectors terminate in precisely drawn circular copper rivets. Flat spot colors, restrained tactile screen print, crisp high contrast, legible when reduced to 800 pixels wide. Balance the type and the artwork. No other words, letters, numbers, icons, panels, borders, drop shadows, gradient glow or mockup. Keep the entire wordmark visible.

## Online Retail

The [retail illustration](../docs/assets/retail.webp) was generated through
the Codex subscription (`codex-image --provider codex`) and encoded in
Rust as a 1200 × 400 WebP. A basket, a sparse purchase matrix and a
shortlist use the same petrol, copper and seafoam palette as the banner.
The artwork carries no measurements; Rust draws the score charts from
the experiment records.

The [candidate search illustration](../docs/assets/candidates.webp)
uses the same Codex subscription and Rust WebP pipeline. The three
alarm clocks are the first shopper’s strongest text matches. The grid
and catalog cards are schematic.

The [shared buyers illustration](../docs/assets/related.webp) connects a
green alarm clock to ivory kitchen scales. These are products 82 and 68
in the bundled catalog. The baskets symbolize shared buyers. Codex Image
generated the 1920 × 640 original via `--provider codex`. Rust resized it
to 1200 × 400 using Lanczos3 and encoded the reduced palette as WebP.

The [hybrid illustration](../docs/assets/hybrid.webp) shows the toy
rankings used in [lesson 12](../notebooks/hybrid.ipynb). The teapot
comes second in both lists. Codex Image generated the 1920 × 640
original via the Codex subscription. Rust resized it with Lanczos3,
reduced the palette and verified the 1200 × 400 WebP by decoding it.

The [index illustration](../docs/assets/indexing.webp) shows one catalog
box and four paths for parallel searches. The product cards are symbolic.
Codex Image generated the 1920 × 640 original via `--provider codex`.
Rust resized it with Lanczos3, reduced the palette and verified the
1200 × 400 WebP against the encoded pixels.

The [request illustration](../docs/assets/requests.webp) compares one
shopping basket with a batch of four. Codex Image generated the
1920 × 640 original via the Codex subscription. Rust resized it to
1200 × 400 with Lanczos3, reduced the palette and checked the decoded
WebP against the pixels before encoding.

## Letter Recognition

The [confidence illustration](../docs/assets/confidence.webp) pairs a
printed U with an adjustment dial and the three letters suggested for
test row 12. Codex Image generated the 1920 × 640 original through the
Codex subscription (`--provider codex`). Rust resized the image with
Lanczos3, reduced the palette and checked that the 1200 × 400 WebP
decoded to the same pixels. The dial is illustrative; the probabilities
in the interactive example come from the measured classifier.

## Peer votes

The [peer votes illustration](../docs/assets/peer-votes.webp) shows
one vote split between two items that share a basket with a mug.
Codex Image generated the 1920 × 640 screen-print illustration via the
Codex subscription (`--provider codex`). Rust resized it with Lanczos3,
reduced the palette and verified all 1200 × 400 pixels after decoding WebP.

## Trimming a graph

The [product links illustration](../docs/assets/graph-sweep.webp) shows
the same five products before and after removing links. Codex Image
generated the original through the Codex subscription (`--provider codex`).
Rust converted and verified the 1200 × 400 WebP. The links illustrate
the operation; the measurements come from the Retail validation window.

## Repeat purchases

The [repeat purchases illustration](../docs/assets/repeats.webp) pairs
a familiar striped mug with a new teapot. Codex Image generated the
1920 × 640 original through the Codex subscription (`--provider codex`).
Rust resized it with Lanczos3, reduced the palette and verified every
pixel after decoding the 1200 × 400 WebP.

## Ranking the first ten

The [ranking illustration](../docs/assets/rank-weighting.webp) moves a
red alarm clock ahead of the other items on a shelf. Codex Image generated
the original 1920 × 640 image through the Codex subscription (`--provider
codex`). Rust resized it with Lanczos3, rounded the RGB channels and
checked all 480,000 pixels after decoding the 1200 × 400 WebP. The
rank changes in the viewer come from the measured validation lists.

## Hash buckets

The [bucket illustration](../docs/assets/hash-buckets.webp) shows a cup
and an alarm clock sending their tags to the same tray. The subscription
image tool (`gpt-codex-images`) generated the 2172 × 724 original.
Rust resized it and verified all 480,000 pixels of the decoded 1200 × 400
WebP. The items illustrate a collision. The measured example uses a
harmonica and paper bunting from the Retail catalog.

## Purchase age

The [shelf illustration](../docs/assets/decay.webp) shows the doormat,
red clock and candle holder from one shopper’s history. The subscription
image tool (`gpt-codex-images`) produced the original 2172 × 724 image.
Rust resized it with Lanczos3, rounded RGB channels to multiples of four
and verified all 480,000 pixels of the decoded 1200 × 400 WebP. The
fading dots illustrate time. The measured values come from the Retail lists.

## Regression labels

The [loss illustration](../docs/assets/robust.webp) pairs a car and an
abalone with an outlying point. The [scaling illustration](../docs/assets/scaling.webp)
shows a caliper measuring the shell. Codex Image generated both 1920 × 640
originals through the Codex subscription (`--provider codex`). Rust resized
them with Lanczos3, reduced the palette and checked all 1200 × 400 pixels
after decoding each WebP. The marks are illustrative. The comparisons
use the archived predictions and timings.

## Recommendation variety

Codex Image generated the [two shelves](../docs/assets/diversity.webp)
at 1920 × 640 and the [15 product icons](../docs/assets/diversity-items.webp)
at 1600 × 960 through the Codex subscription (`--provider codex`).
Rust took the central 240 × 240 pixels of each icon, resized each to
128 × 128 and packed them into a single 640 × 384 image. Both the
1200 × 400 header and the icon sheet use Lanczos3, a reduced palette
and a pixel-by-pixel check after decoding the lossless WebP. The icons
illustrate catalog items; their order comes from the lesson’s exported IDs.

## Sparse prediction

Codex Image generated the [desktop and feature grid](../docs/assets/sparse-inputs.webp)
at 1920 × 640 through the Codex subscription (`--provider codex`). Rust
resized it to 1200 × 400 with Lanczos3, rounded the color channels to
multiples of four and verified every decoded pixel of the lossless WebP.
The illustration is conceptual. The animated grid in the chapter uses
the fitted columns for the first ten validation visitors.

## Embedding reuse

Codex Image generated the [card punch](../docs/assets/embedding-reuse.webp)
at 1920 × 640 through the Codex subscription (`--provider codex`).
Rust resized the image with Lanczos3, rounded each color channel to a
multiple of four and verified the decoded 1200 × 400 WebP pixel by pixel.
The card illustrates reuse. The chapter’s animated coordinates are
the actual float32 outputs of the lesson 10 network.

## Letter neighbors

The [type tray](../docs/assets/letter-neighbors.webp) illustrates validation
row 9 in UCI Letter Recognition. Its nearest standardized input is an H;
its nearest learned vector belongs to a D. The dataset supplies measurements,
not pictures of the letters. Codex Image generated the original 1920 × 640
illustration via the subscription (`--provider codex`). Rust resized it to
1200 × 400 with Lanczos3, rounded the color channels to multiples of four
and checked the decoded WebP against every pixel.

## Handwritten digits

The [opening illustration](../docs/assets/digit-votes.webp) follows a
penciled eight through a network and three votes. Codex Image generated
the 1920 × 640 screenprint via the subscription (`--provider codex`).
Rust resized it to 1200 × 400 with Lanczos3, rounded channels to multiples
of four and verified every decoded WebP pixel. The interactive grids and
notebook figures use the actual UCI counts in [the examples](../examples/README.md#handwritten-digits).

## Dataset atlas and signals

The [map](../docs/assets/atlas.webp) links three tables in the benchmark
atlas. A [kettle and clock](../docs/assets/energy.webp) illustrate a forecast
and a [waist-worn phone](../docs/assets/motion.webp) illustrates a motion
window. Codex Image generated the originals through the Codex subscription
(`--provider codex`). Rust resized them to 1200 × 400 and verified each
decoded WebP pixel. The lines in the covers are illustrative; the interactive
charts use the archived readings and predictions.

## Messages and calls

A [mail sorter](../docs/assets/spam.webp) separates envelopes for review.
The cord of a [desk phone](../docs/assets/bank.webp) connects a series of
calendar pages with a bank. Both originals came from Codex Image through
the subscription (`--provider codex`) at 1920 × 640. Rust resized them
to 1200 × 400 with Lanczos3, rounded the RGB channels to multiples of four
and verified each decoded WebP pixel. The pictures illustrate the tasks;
the score charts use the labeled data.

## Whole-group folds

Five [trays of motion cards](../docs/assets/folds.webp) illustrate grouping
related observations. Codex Image generated the 1920 × 640 original through
the subscription (`--provider codex`). Rust resized it to 1200 × 400 with
Lanczos3, rounded the RGB channels to multiples of four and verified all
480,000 pixels after decoding the WebP. The cards are illustrative. The
fold counts in the viewer come from the original phone data.

## Bus stops

The [bus leaving the market](../docs/assets/cross-validation.webp)
illustrates the two stops and the separate bridge in lesson 36. Codex
generated the 2172 × 724 original through the subscription image tool.
The Rust converter resized it to 1200 × 400 and checked all 480,000 RGB
pixels after decoding the WebP. The interactive exercise uses the
[nine invented trips](../examples/stops/train.csv).

## Three members on one stem

In [the shared ensemble](../docs/assets/shared-ensemble.webp), three
different iris blooms grow from one stem. The Codex subscription image
tool generated the 2172 × 724 illustration. The web version uses
`cwebp -q 90 -m 6 -metadata none -resize 1200 400`.

## Three couriers, one inbox

In [the review exercise](../docs/assets/ensemble-review.webp), three birds
carry letters toward one tray beside a row of empty cubbies. The Codex
subscription image tool generated the 1920 × 640 original. The 1200 × 400
version uses `cwebp -q 90 -m 6 -metadata none -resize 1200 400`.
The [six review budgets](../docs/assets/ensemble-review.svg) come from
the CLI and the slider uses the archived Spambase validation predictions.

## One more place on the shelf

In [the dense search exercise](../docs/assets/dense-filter.webp), a wren
pushes a roll of spotted tape toward a bag with a rocket on it. They
represent the two hits for shopper 0 in the October shortlist. The
Codex subscription image tool generated the 1920 × 640 illustration.
The web copy uses `cwebp -q 90 -m 6 -metadata none -resize 1200 400`.
The interactive product IDs, cosines and purchases come from the
[verified rankings](dense-filter-ranks.json).

## Just the occupied cells

The [sparse cosine illustration](../docs/assets/csr-cosine.webp) shows
the wren moving a button between two trays. Both hold a spotted teapot,
a rocket bag and buttons. The larger tray also has thirteen empty cells.
The Codex subscription image tool generated the 1920 × 640 original.
The web copy uses `cwebp -q 90 -m 6 -metadata none -resize 1200 400`.

## A thread through the shop

In the [inverted search illustration](../docs/assets/inverted-cosine.webp)
a wren pulls a teal thread through a bag, a teapot and a doormat. The
thread stands for one word linking several products. The real word
lists and scores come from the [shopper 9 trace](posting-lists.json).
The Codex subscription image tool (`gpt-codex-images`) made the
1920 × 640 original. The web copy uses
`cwebp -q 88 -m 6 -sharp_yuv -metadata none -resize 1200 400`.

## A file of receipts

In the [purchase CSV illustration](../docs/assets/purchase-csv.webp),
a wren carries receipts to a card file. The bags and teapots are the
two products sold in the [eight-record example](../examples/tickets/events.csv).
The original 1920 × 640 image came from the Codex subscription image tool.
The web copy uses `cwebp -q 88 -m 6 -sharp_yuv -metadata none -resize 1200 400`.

## A list for one shopper

The [live profile illustration](../docs/assets/live-profiles.webp) shows
a wren feeding one ticket into a hand press. The bag, teapot and clock
on the paper illustrate the idea of a list. The exercise uses the
[example’s recorded products and scores](live-shoppers.json).
The subscription image tool (`gpt-codex-images`) generated the
2172 × 724 original. The 1200 × 400 WebP uses
`cwebp -q 88 -m 6 -sharp_yuv -resize 1200 400`.

## One kitchen at three times

In [the time folds illustration](../docs/assets/time-folds.webp), steam
from a kettle crosses three views of the same house. The clock by the
wren marks the time of a prediction. The Codex subscription image tool
(`gpt-codex-images`) made the 2172 × 724 original. The web version uses
`cwebp -q 88 -m 6 -sharp_yuv -metadata none -resize 1200 400`.

## Line up two files

In [the scoring illustration](../docs/assets/score-folds.webp), a wren
checks a pair of punched paper strips. The shorter strip represents
predictions for just the last part of the source. The Codex subscription
image tool (`gpt-codex-images`) made the 2172 × 724 original. The web copy
uses `cwebp -q 88 -m 6 -sharp_yuv -metadata none -resize 1200 400`.
The interactive strips below it use the actual record counts.

## Three scores, one list

The [three songbirds](../docs/assets/rank-ensemble.webp) sit on wires
that meet on their way to a bistro. The original 2170 × 725 illustration
came from the Codex subscription image tool. `cwebp -q 90 -m 6 -metadata
none -resize 1200 400` made the web version. The rankings below it come
from three saved model outputs on the restaurant validation rows.

## Three rankers share a workspace

The [birds at the counter](../docs/assets/ensemble-session.webp) keep
three menu cards in one wooden rail. The Codex subscription image tool
generated the 2172 × 724 original. `cwebp -q 90 -m 6 -metadata none
-resize 1200 400` produced the web version. The charts and round
selector use recorded measurements, independently of the illustration.

## One message, two outputs

The [kingfisher and the printing rollers](../docs/assets/text-pair.webp)
show one card producing two strips of paper. The Codex subscription
image tool generated the original 2172 × 724 illustration. The web
copy uses `cwebp -q 90 -m 6 -metadata none -resize 1200 400`.

## Searching a news archive

In [matching headlines](../docs/assets/story-search.webp) a bird follows
two descriptions of the same lighthouse. In [available titles](../docs/assets/story-filter.webp)
it chooses from a tray with just three cards: a lighthouse, a market
and a ferry, the three titles in the Harbor exercise. Both illustrations
were generated through the Codex subscription image tool. The second
used a 2172 × 724 source and `cwebp -q 90 -m 6 -metadata none -resize
1200 400`. The numbered cards in the interactive example come from
the measured news searches.

In [three BM25 engines](../docs/assets/story-engines.webp) the same
ferry appears from three angles. The Codex subscription image tool
generated the 2172 × 724 original. We used `cwebp -q 90 -m 6 -metadata
none -resize 1200 400` for the manual. The lists and scores below the
illustration come from the three engines’ recorded exports.

In [the index budget](../docs/assets/story-build.webp) the first card
fits in a book pocket beside a drawer of cards. The Codex subscription
image tool generated the 2172 × 724 illustration. We used `cwebp -q 90
-m 6 -metadata none -resize 1200 400` for the web copy.

## Choosing from the shelf

In [the stock exercise](../docs/assets/hybrid-stock.webp), a bird
matches a card to a mug on a shelf. A chalk outline marks the missing
jug. The Codex subscription image tool generated the 2172 × 724
original. The web version uses `cwebp -q 90 -m 6 -metadata none
-resize 1200 400`. Product IDs and votes in the viewer come from the
Retail comparison.

## A fifth suggestion

The [Snap illustration](../docs/assets/snap.webp) connects a felt
flower kit and butterfly heart to a pair of cards. The butterfly motif
is invented. The [ranked products](snap.json) come from shopper 2738’s
two archived lists. The Codex subscription image tool (`gpt-codex-images`)
made the 2172 × 724 original. The web copy uses
`cwebp -q 88 -m 6 -sharp_yuv -metadata none -resize 1200 400`.

## A missing plate

In [the sparse report illustration](../docs/assets/sparse-reports.webp),
a goldfinch checks the mug, bowl and tea tin in score order. The chalk
circle is the plate that never made the list. The Codex subscription
image tool (`gpt-codex-images`) made the 2172 × 724 original. We used
`cwebp -q 88 -m 6 -sharp_yuv -metadata none -resize 1200 400` for the manual.

## Three beams and a slate

In [Prism](../docs/assets/prism.webp), a wren watches three beams meet
on one handwritten digit. In [the mailroom](../docs/assets/slate.webp),
a nuthatch can wipe a slate clean between letters, like the CPU scorer
reusing its working space. The Codex subscription image tool
(`gpt-codex-images`) produced both original 2172 × 724 illustrations.
The web copies are 1200 × 400. For the slate we used
`cwebp -q 88 -m 6 -sharp_yuv -metadata none -resize 1200 400`.

## Two clocks

At the [sorting desk](../docs/assets/clocks.webp) one stopwatch times a
whole stack of letters, the other a single delivery. The nuthatch returns
from the allocation lesson. The Codex subscription image tool
(`gpt-codex-images`) made the 2172 × 724 original. The web copy uses
`cwebp -q 88 -m 6 -sharp_yuv -metadata none -resize 1200 400`.

## Two readers, one list

The [news trays](../docs/assets/trays.webp) hold a globe, a sailboat and
a rocket. The [printing press](../docs/assets/press.webp) makes matching
copies. In [the shared edition](../docs/assets/broadsheet.webp), the
nuthatch and goldfinch can read the same sheet. The Codex subscription
image tool (`gpt-codex-images`) produced the originals. For the new
2172 × 724 sheet we used
`cwebp -q 88 -m 6 -sharp_yuv -metadata none -resize 1200 400`.

## Counting the mail

For the [fixed-width experiment](../docs/residual-speed.md), the
[nuthatch with an abacus](../docs/assets/abacus.webp) moves one letter
at a time. The Codex subscription image tool (`gpt-codex-images`)
produced the original 2172 × 724 woodcut illustration. The web copy
uses `cwebp -q 88 -m 6 -sharp_yuv -metadata none -resize 1200 400`.

## One open drawer

The [key diagram](../docs/assets/key-column.svg) uses a repeating SVG
pattern for the 256 hash buckets. Count from zero across the rows:
the first drawer in the third row is bucket 32. The [Rust example](../examples/shared_key.rs)
checks the final column against the fitted sparse row.
