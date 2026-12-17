import type { Department } from "../lib/api";

interface Props {
  busy: boolean;
  onChoose: (department: Department | null) => void;
}

/** First question of a session. The answer filters this session only and is never logged. */
export function DepartmentQuestion({ busy, onChoose }: Props) {
  return (
    <fieldset className="survey" disabled={busy}>
      <legend>Which section should we show you?</legend>
      <p className="survey-hint">
        Your answer limits this session to one section. It is deleted when the session ends and is not written to the
        evaluation log.
      </p>
      <div className="actions">
        <button type="button" onClick={() => onChoose("Men")}>
          Men
        </button>
        <button type="button" onClick={() => onChoose("Women")}>
          Women
        </button>
        <button type="button" className="secondary" onClick={() => onChoose(null)}>
          Prefer not to say
        </button>
      </div>
    </fieldset>
  );
}
