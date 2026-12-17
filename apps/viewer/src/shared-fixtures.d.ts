declare module "@shared-fixtures/citation_grammar.json" {
  const value: {
    allowed_schemes: string[];
    empty_beats: string;
    signal_schemes: string[];
    identity_ref_schemes: string[];
    scheme_to_wiki_type: Record<string, string>;
    wiki_type_to_scheme: Record<string, string>;
    cases: Array<{
      name: string;
      href: string;
      parsed: { scheme: string; id: string; beats: number[] | "all"; leads: string[] };
      formatted: string;
      wiki: { type: string; id: string } | null;
    }>;
  };
  export default value;
}

declare module "@shared-fixtures/graph_type_to_wiki.json" {
  const value: Record<string, string>;
  export default value;
}
