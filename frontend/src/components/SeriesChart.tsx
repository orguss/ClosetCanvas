import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

export interface SeriesSpec {
  key: string;
  label: string;
  color: string;
}

interface Props {
  data: Record<string, number | string>[];
  xKey: string;
  series: SeriesSpec[];
  yDomain: [number, number];
  referenceY?: { value: number; label: string };
  ariaLabel: string;
}

/**
 * Line chart with a legend, a hover tooltip, and a data-table fallback.
 * One y-axis only. Colors come from the dataviz categorical slots.
 */
export function SeriesChart({ data, xKey, series, yDomain, referenceY, ariaLabel }: Props) {
  return (
    <figure aria-label={ariaLabel}>
      <div className="chart-box">
        <ResponsiveContainer width="100%" height={260}>
          <LineChart data={data} margin={{ top: 8, right: 16, bottom: 8, left: 8 }}>
            <CartesianGrid stroke="var(--grid)" strokeDasharray="2 4" />
            <XAxis dataKey={xKey} stroke="var(--text-secondary)" />
            <YAxis domain={yDomain} stroke="var(--text-secondary)" />
            <Tooltip />
            <Legend />
            {referenceY ? (
              <ReferenceLine
                y={referenceY.value}
                stroke="var(--text-secondary)"
                strokeDasharray="4 4"
                label={referenceY.label}
              />
            ) : null}
            {series.map((spec) => (
              <Line
                key={spec.key}
                dataKey={spec.key}
                name={spec.label}
                stroke={spec.color}
                strokeWidth={2}
                dot={{ r: 3 }}
                isAnimationActive={false}
              />
            ))}
          </LineChart>
        </ResponsiveContainer>
      </div>
      <details>
        <summary>View as table</summary>
        <table>
          <thead>
            <tr>
              <th scope="col">{xKey}</th>
              {series.map((spec) => (
                <th key={spec.key} scope="col">
                  {spec.label}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {data.map((row) => (
              <tr key={String(row[xKey])}>
                <th scope="row">{String(row[xKey])}</th>
                {series.map((spec) => (
                  <td key={spec.key}>
                    {typeof row[spec.key] === "number"
                      ? (row[spec.key] as number).toFixed(3)
                      : "—"}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </details>
    </figure>
  );
}
