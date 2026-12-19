// Costs are represented in whole cents. Each row is an aggregate period or group.
export function example() {
  const actual = [
    2400, 3700, 1800, 4100, 6200, 2950, 7150, 8400, 5900, 9200, 4550, 10500,
    7400, 12200, 8020, 13900, 16400, 11700, 17600, 19800, 21400, 15600, 23100,
    26400,
  ];
  const errorsA = [
    120, -240, 320, -310, 520, 120, -80, 430, -600, 300, -550, 470, -320, -2250,
    180, -2600, -3400, 510, -3700, -4200, -4400, 280, -5250, -6300,
  ];
  const errorsB = [
    -800, 510, -200, 950, -720, 580, 1050, -830, 450, -950, 900, 570, -640,
    1020, -720, 610, -930, 430, -1450, 1200, -1380, -1150, 1720, -1800,
  ];
  return actual.map((v, i) =>
    [v, v + errorsA[i], v + errorsB[i]].map((n) => n * 100),
  );
}
export function parse(text) {
  if (text.length > 500000)
    throw Error("Keep the table under 500,000 characters.");
  const lines = text.trim().split(/\r?\n/);
  if (lines.length < 2 || lines.length > 10001)
    throw Error("Include a header and 1–10,000 rows.");
  const sep = ["\t", ";", ","].find((c) => lines[0].includes(c));
  const split = (line) =>
    line.split(sep).map((x) =>
      x
        .trim()
        .replace(/^"([^"]*)"$/, "$1")
        .trim(),
    );
  const keys = split(lines[0]).map((x) => x.toLowerCase());
  const order = ["actual", "a", "b"].map((x) => keys.indexOf(x));
  if (!sep || keys.length !== 3 || order.includes(-1))
    throw Error("Include exactly three columns named actual, A and B.");
  return lines.slice(1).map((line, i) => {
    const values = split(line);
    if (
      values.length !== 3 ||
      values.some((v) => !/^\d{1,9}([.,]\d{1,2})?$/.test(v))
    )
      throw Error(
        "Check row " +
          (i + 2) +
          ". Use non-negative amounts with up to two decimals, without currency signs or thousands separators.",
      );
    return order.map((j) =>
      Math.round(Number(values[j].replace(",", ".")) * 100),
    );
  });
}
export function metrics(rows, column, tolerance) {
  let abs = 0,
    squared = 0,
    net = 0,
    within = 0,
    under = 0;
  const errors = rows.map((row, id) => {
    const error = row[column] - row[0];
    abs += Math.abs(error);
    squared += error ** 2;
    net += error;
    if (Math.abs(error) <= tolerance) within++;
    if (error < 0) under++;
    return { id: id + 1, actual: row[0], forecast: row[column], error };
  });
  const n = rows.length;
  return {
    mae: abs / n,
    rmse: Math.sqrt(squared / n),
    net,
    within,
    under,
    errors: errors.sort((a, b) => Math.abs(b.error) - Math.abs(a.error)),
  };
}
export function csv(rows, tolerance) {
  return [
    "Forecast,Rows,Tolerance,MAE,RMSE,Net error,Within tolerance,Underestimates",
    ...[1, 2].map((col) => {
      const m = metrics(rows, col, tolerance);
      return [
        col === 1 ? "A" : "B",
        rows.length,
        ...[tolerance, m.mae, m.rmse, m.net].map((n) => (n / 100).toFixed(2)),
        m.within,
        m.under,
      ].join(",");
    }),
  ].join("\r\n");
}
