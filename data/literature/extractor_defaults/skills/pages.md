# Page markers

The Python loop writes `===== PAGE n =====` before your body. Do not emit that line yourself.

If the whole page is skip-only, return an empty body. The page marker is still stored so numbering stays aligned with the PDF.
