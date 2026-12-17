import type { SignalLabelsPayload } from "../../types";
import { territoryCaption } from "../../utils/signalLabels";

type SignalLabelsStripProps = {
  labels: SignalLabelsPayload;
  showDiagnoses: boolean;
  showTerritories: boolean;
};

export function SignalLabelsStrip({
  labels,
  showDiagnoses,
  showTerritories,
}: SignalLabelsStripProps) {
  if (!(showDiagnoses && labels.diagnoses.length) && !(showTerritories && labels.territories.length)) {
    return null;
  }

  return (
    <div className="signal-labels-strip" data-testid="signal-labels-strip">
      {showDiagnoses
        ? labels.diagnoses.map((diagnosis, index) => (
          <span
            key={`${diagnosis.id}-${index}`}
            className="signal-labels-chip"
            data-testid={`signal-labels-diagnosis-${diagnosis.id}`}
            title={diagnosis.group ? `${diagnosis.group}: ${diagnosis.label}` : diagnosis.label}
          >
            {diagnosis.group ? `${diagnosis.group}: ${diagnosis.label}` : diagnosis.label}
          </span>
        ))
        : null}
      {showTerritories
        ? labels.territories.map((territory) => {
          const caption = territoryCaption(territory);
          const head = territory.label ? `${territory.artery} \u00b7 ${territory.label}` : territory.artery;
          const leads = territory.leads;
          return (
            <span
              key={territory.id}
              className="signal-labels-chip signal-labels-chip--territory"
              data-testid={`signal-labels-territory-${territory.id}`}
              title={caption}
            >
              {head}
              {leads.length > 0 ? (
                <>
                  <span className="signal-labels-arrow" aria-hidden="true">{" \u2192 "}</span>
                  <span className="signal-labels-leads">{leads.join(", ")}</span>
                </>
              ) : null}
            </span>
          );
        })
        : null}
    </div>
  );
}
