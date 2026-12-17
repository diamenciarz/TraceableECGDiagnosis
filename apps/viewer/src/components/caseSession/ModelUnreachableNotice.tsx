import {
  MODEL_UNREACHABLE_FIX_HINT,
  MODEL_UNREACHABLE_NOTICE,
  MODEL_UNREACHABLE_WAIT_HINT,
  type ModelUnreachableNoticeState,
} from "../../utils/caseSession";

type ModelUnreachableNoticeProps = {
  visible?: boolean;
  notice?: ModelUnreachableNoticeState | null;
};

export function ModelUnreachableNotice({
  visible = false,
  notice = null,
}: ModelUnreachableNoticeProps) {
  if (!visible && !notice) {
    return null;
  }
  const message = notice?.message || MODEL_UNREACHABLE_NOTICE;
  const marker = notice?.user_fixable
    ? MODEL_UNREACHABLE_FIX_HINT
    : notice?.wait
      ? MODEL_UNREACHABLE_WAIT_HINT
      : "";
  return (
    <aside className="model-unreachable-notice" role="status" data-testid="model-unreachable-notice">
      <p className="model-unreachable-notice-message" data-testid="model-unreachable-message">
        {message}
      </p>
      {marker ? (
        <p className="model-unreachable-notice-marker" data-testid="model-unreachable-marker">
          {marker}
        </p>
      ) : null}
    </aside>
  );
}
