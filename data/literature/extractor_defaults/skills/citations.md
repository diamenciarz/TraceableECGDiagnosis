# Citations

In-text pointers use LaTeX-like cite tokens with **no spaces** after commas:

```
\cite{2,3}
\cite{6,7,8}
```

Ranges in the source PDF (`ref. [6–8]`) must be expanded to a comma list so each id can match an article.

Do not leave superscript numbers or `ref. [99, 104]` in the body.

The References chapter is a `## References` heading. Each entry is one paragraph:

```
\article{1} Hammer A. Ein Fall von thrombotischem Verschlusse einer der Kranzarterien des Herzens. Wien Med Wschr 1878;28:97–102.
```

Do not keep `1.` numbering. The number inside `\article{n}` must match `\cite{n}`.
