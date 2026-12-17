import { useState } from "react";
import type { SlateItem } from "../lib/api";

const PICK_COUNT = 3;

interface Props {
  items: SlateItem[];
  busy: boolean;
  onSubmit: (productIds: string[]) => void;
}

/** Nine spread-out products. The user picks three they like. Order among picks is not asked. */
export function OnboardingGrid({ items, busy, onSubmit }: Props) {
  const [picked, setPicked] = useState<string[]>([]);

  function toggle(productId: string) {
    setPicked((current) => {
      if (current.includes(productId)) return current.filter((id) => id !== productId);
      if (current.length >= PICK_COUNT) return current;
      return [...current, productId];
    });
  }

  return (
    <section aria-labelledby="onboarding-heading">
      <h1 id="onboarding-heading">Pick three you like</h1>
      <p className="lead">
        These nine items are spread across the catalog. Choose the three you like most. Your first slate is based on
        them.
      </p>
      <p className="round-counter" aria-live="polite">
        {picked.length} of {PICK_COUNT} picked
      </p>
      <ul className="onboarding-grid" aria-label="nine products, choose three">
        {items.map((item) => {
          const selected = picked.includes(item.product_id);
          const full = picked.length >= PICK_COUNT && !selected;
          return (
            <li key={item.product_id}>
              <button
                type="button"
                className={selected ? "onboarding-card onboarding-card--selected" : "onboarding-card"}
                aria-pressed={selected}
                aria-label={item.title ?? item.product_id}
                disabled={busy || full}
                onClick={() => toggle(item.product_id)}
              >
                {item.image_url ? (
                  <img
                    className="slate-image"
                    src={item.image_url}
                    alt=""
                    onError={(event) => {
                      (event.currentTarget as HTMLImageElement).style.visibility = "hidden";
                    }}
                  />
                ) : (
                  <div className="slate-image slate-image--missing" aria-hidden="true" />
                )}
                <span className="slate-sub">{item.clothing_type ?? "item"}</span>
              </button>
            </li>
          );
        })}
      </ul>
      <div className="actions">
        <button type="button" disabled={busy || picked.length !== PICK_COUNT} onClick={() => onSubmit(picked)}>
          Use these three
        </button>
      </div>
    </section>
  );
}
