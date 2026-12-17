import type { LeadsBlock } from "../../types";

type ContiguousLeadMapProps = {
  block: LeadsBlock;
};

export function ContiguousLeadMap({ block }: ContiguousLeadMapProps) {
  const groups = (block.groups ?? []).flatMap((group) => {
    const name = (group.name || "").trim();
    const leads = (group.leads ?? []).map((lead) => lead.trim()).filter(Boolean);
    return name && leads.length ? [{ name, leads }] : [];
  });
  const met = new Set(block.met ?? []);
  return (
    <article className="report-widget report-leads" data-testid="report-leads">
      <header className="report-widget-title">Contiguous leads</header>
      <div className="report-lead-groups">
        {groups.map((group) => {
          const active = met.has(group.name);
          return (
            <section key={group.name} data-met={active ? "true" : "false"} className={active ? "is-met" : undefined}>
              <h4>{group.name}</h4>
              <ul>
                {group.leads.map((lead) => (
                  <li key={lead}>{lead}</li>
                ))}
              </ul>
            </section>
          );
        })}
      </div>
    </article>
  );
}
