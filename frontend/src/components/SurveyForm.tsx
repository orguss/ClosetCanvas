import { useState } from "react";

interface Props {
  busy: boolean;
  onSubmit: (score: number | null) => void;
}

const SCORES = [1, 2, 3, 4, 5];

/** One question, asked after Stop. Skipping is always allowed. */
export function SurveyForm({ busy, onSubmit }: Props) {
  const [score, setScore] = useState<number | null>(null);

  return (
    <form
      className="survey"
      onSubmit={(event) => {
        event.preventDefault();
        onSubmit(score);
      }}
    >
      <fieldset disabled={busy}>
        <legend>How well do these 5 match your taste?</legend>
        <div className="survey-scale">
          {SCORES.map((value) => (
            <label key={value}>
              <input
                type="radio"
                name="survey-score"
                value={value}
                checked={score === value}
                onChange={() => setScore(value)}
              />
              {value}
            </label>
          ))}
        </div>
        <p className="survey-hint">1 = not at all, 5 = very well</p>
        <div className="actions">
          <button type="submit" disabled={busy || score === null}>
            Submit and finish
          </button>
          <button type="button" className="secondary" disabled={busy} onClick={() => onSubmit(null)}>
            Skip and finish
          </button>
        </div>
      </fieldset>
    </form>
  );
}
