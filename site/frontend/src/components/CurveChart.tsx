import { Area, CartesianGrid, ComposedChart, Legend, Line, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";

export interface CurveSeries {
  name: string;
  color: string;
  mean: number[];
  ci_low: number[];
  ci_high: number[];
}

interface Props {
  series: CurveSeries[];
  ariaLabel: string;
  yLabel: string;
}

/** Mean lines with 95% CI bands, one y-axis. Bands are stacked areas. */
export function CurveChart({ series, ariaLabel, yLabel }: Props) {
  const rounds = series[0]?.mean.length ?? 0;
  const data = Array.from({ length: rounds }, (_, index) => {
    const row: Record<string, number> = { round: index + 1 };
    for (const spec of series) {
      row[`${spec.name}`] = spec.mean[index];
      row[`${spec.name} CI low`] = spec.ci_low[index];
      row[`${spec.name} CI band`] = spec.ci_high[index] - spec.ci_low[index];
    }
    return row;
  });

  return (
    <figure aria-label={ariaLabel}>
      <div className="chart-box">
        <ResponsiveContainer width="100%" height={280}>
          <ComposedChart data={data} margin={{ top: 8, right: 16, bottom: 8, left: 8 }}>
            <CartesianGrid stroke="var(--grid)" strokeDasharray="2 4" />
            <XAxis dataKey="round" stroke="var(--text-secondary)" label={{ value: "round", position: "insideBottom", offset: -4 }} />
            <YAxis stroke="var(--text-secondary)" label={{ value: yLabel, angle: -90, position: "insideLeft" }} />
            <Tooltip />
            <Legend />
            {series.flatMap((spec) => [
              <Area
                key={`${spec.name}-low`}
                dataKey={`${spec.name} CI low`}
                stackId={spec.name}
                stroke="none"
                fill="transparent"
                legendType="none"
                isAnimationActive={false}
              />,
              <Area
                key={`${spec.name}-band`}
                dataKey={`${spec.name} CI band`}
                stackId={spec.name}
                stroke="none"
                fill={spec.color}
                fillOpacity={0.18}
                legendType="none"
                isAnimationActive={false}
              />,
            ])}
            {series.map((spec) => (
              <Line
                key={spec.name}
                dataKey={spec.name}
                name={spec.name}
                stroke={spec.color}
                strokeWidth={2}
                dot={{ r: 3 }}
                isAnimationActive={false}
              />
            ))}
          </ComposedChart>
        </ResponsiveContainer>
      </div>
      <details>
        <summary>View as table</summary>
        <table>
          <thead>
            <tr>
              <th scope="col">round</th>
              {series.map((spec) => (
                <th key={spec.name} scope="col">
                  {spec.name} mean [95% CI]
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {data.map((row) => (
              <tr key={row.round}>
                <th scope="row">{row.round}</th>
                {series.map((spec, index) => (
                  <td key={spec.name}>
                    {spec.mean[index].toFixed(3)} [{spec.ci_low[index].toFixed(3)}, {spec.ci_high[index].toFixed(3)}]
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
