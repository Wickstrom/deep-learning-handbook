# Figure sources

Draw.io sources for the figures in the slide decks. The `.drawio` files are
editable in the draw.io desktop app and are tracked in git.

## Layout

```text
figures/<lecture>/<name>.drawio  ->  slides/assets/<lecture>/<name>.svg
```

For example, `figures/06/rnn_unrolled.drawio` exports to
`slides/assets/06/rnn_unrolled.svg` and is referenced from a Lecture 6 slide as
`assets/06/rnn_unrolled.svg`.

## Workflow

1. Open the `.drawio` file in draw.io and edit it.
2. Export the SVG from the command line:

   ```bash
   ./scripts/export_figures.sh              # all figures
   ./scripts/export_figures.sh 06           # one lecture
   ./scripts/export_figures.sh 06/rnn_unrolled.drawio
   ```

3. Rebuild the decks with `./scripts/build_decks.sh`.

Export with the light theme and a white background so the figure matches the
slides. Keep scalar, vector and matrix labels consistent with the course
notation.

## Credits

When a figure is adapted from a published source, keep the credit in the slide
caption or nearby text. For example, `06/rnn_unrolled.drawio` is adapted from
Olah (2015), *Understanding LSTM Networks*:
<https://colah.github.io/posts/2015-08-Understanding-LSTMs/>.
