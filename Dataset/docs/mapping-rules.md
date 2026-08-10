# Mapping and provenance rules

1. Normalize Unicode and minus signs; preserve the original string.
2. Parse the strict filename contract. Quarantine unknown suffixes.
3. Join `(directory, specimen No.)` exactly.
4. If no exact key exists, allow only one unique parsed
   `(series, temperature, elapsed, specimen No.)` match.
5. Never fuzzy-match basenames or select the first duplicate.
6. Keep workbook cell, sheet, row, raw folder, and correction provenance.
7. Compute Y-only and X+Y averages independently; do not trust a mixed stored
   average definition.
8. Treat `X` as the sole exposed-surface synthesis source; `Y` and `Y-L` are
   auxiliary, not model inputs.
9. Report a missing or duplicate `X` primary surface; never substitute another
   view.

The same specimen number repeated across elapsed-day directories is one temporal
group within a temperature condition. Different temperature groups with the same
number are different specimens.
