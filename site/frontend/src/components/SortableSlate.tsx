import { DragDropProvider } from "@dnd-kit/react";
import { isSortable, useSortable } from "@dnd-kit/react/sortable";
import type { SlateItem } from "../lib/api";

const RANK_LABELS = [
  "most preferred",
  "",
  "",
  "",
  "least preferred",
];

interface CardProps {
  item: SlateItem;
  index: number;
  count: number;
  disabled: boolean;
  onMove: (from: number, to: number) => void;
}

function SortableCard({ item, index, count, disabled, onMove }: CardProps) {
  const { ref } = useSortable({ id: item.product_id, index });
  const label = RANK_LABELS[index] ?? "";

  return (
    <li ref={ref} className="slate-card" data-testid="slate-card">
      <span className="rank-badge" aria-label={`rank ${index + 1}`}>
        {index + 1}
      </span>
      {item.image_url ? (
        <img
          className="slate-image"
          src={item.image_url}
          alt={item.title ?? "product image"}
          onError={(event) => {
            (event.currentTarget as HTMLImageElement).style.visibility = "hidden";
          }}
        />
      ) : (
        <div className="slate-image slate-image--missing" aria-hidden="true" />
      )}
      <div className="slate-meta">
        <div className="slate-title">{item.title ?? item.product_id}</div>
        <div className="slate-sub">
          {item.clothing_type ?? "item"}
          {label ? ` · ${label}` : ""}
        </div>
      </div>
      <div className="slate-buttons">
        <button
          type="button"
          aria-label={`move ${item.title ?? item.product_id} up`}
          disabled={disabled || index === 0}
          onClick={() => onMove(index, index - 1)}
        >
          ↑
        </button>
        <button
          type="button"
          aria-label={`move ${item.title ?? item.product_id} down`}
          disabled={disabled || index === count - 1}
          onClick={() => onMove(index, index + 1)}
        >
          ↓
        </button>
      </div>
    </li>
  );
}

interface Props {
  items: SlateItem[];
  disabled: boolean;
  onMove: (from: number, to: number) => void;
}

/** Five cards in rank order. Drag, or use the up/down buttons from the keyboard. */
export function SortableSlate({ items, disabled, onMove }: Props) {
  return (
    <DragDropProvider
      onDragEnd={(event) => {
        if (event.canceled || disabled) return;
        const { source } = event.operation;
        if (isSortable(source) && source.initialIndex !== source.index) {
          onMove(source.initialIndex, source.index);
        }
      }}
    >
      <ol className="slate-list" aria-label="slate, most to least preferred">
        {items.map((item, index) => (
          <SortableCard
            key={item.product_id}
            item={item}
            index={index}
            count={items.length}
            disabled={disabled}
            onMove={onMove}
          />
        ))}
      </ol>
    </DragDropProvider>
  );
}
