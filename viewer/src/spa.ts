import * as T from 'three';

// Viewer row indices only. The restored edge is the anchor even where the
// photographed stripe lies several metres inside or outside that edge.
export function matchesSpa(hash: string, rows: number) {
  return rows === 4782 && [
    '10f78e990aa75228e463247f1d725f0ed3f9d4a8847b06a45c13a8fedd31ac16',
    '8f52210ac05350f0c408006f1874f1c1a671564be895f90651c58f7901e2b241',
    'c0eeb372d6ff29bf553bc416f12c045475f5da0dc264dda6bacaab12978252e9',
    'b015014eb47feb8a76d166e0b5cd9f1e5a4bda984167d6120adfc38340711089',
  ].includes(hash);
}

type Side = 'left' | 'right';
type Surface = 'paved' | 'gravel' | 'grass' | 'paint';
type Zone = [first: number, last: number, side: Side, surface: Surface, width?: number];

// September atlas, sampled normal to both edges. Widths are illustrative
// metres. Omitted widths identify runoff without a raised kerb.
const zones: Zone[] = [
  // La Source
  [240, 264, 'right', 'paved', 0.78], [235, 263, 'left', 'paved'],
  [264, 351, 'left', 'gravel', 0.96],
  // Eau Rouge and Raidillon
  [690, 799, 'left', 'paved', 0.94], [747, 822, 'right', 'grass', 0.85],
  [800, 893, 'left', 'paint', 0.84], [856, 1033, 'right', 'paint', 0.98],
  [894, 982, 'left', 'paint'],
  // Les Combes and Malmedy
  [1573, 1637, 'left', 'paved', 0.84], [1634, 1665, 'right', 'gravel', 0.8],
  [1680, 1735, 'left', 'paved', 0.82], [1732, 1806, 'right', 'gravel', 0.9],
  [1752, 1809, 'left', 'grass', 0.82], [1810, 1878, 'left', 'gravel'],
  [1879, 1925, 'left', 'paved', 0.88], [1893, 1941, 'right', 'grass', 0.76],
  // Bruxelles and the following left
  [1994, 2039, 'left', 'grass', 0.85], [2040, 2126, 'left', 'paint'],
  [2025, 2138, 'right', 'grass', 0.76], [2127, 2178, 'left', 'gravel', 0.94],
  [2175, 2225, 'right', 'paved', 0.8], [2231, 2258, 'left', 'grass', 0.76],
  [2266, 2335, 'right', 'paved', 0.88],
  // Pouhon
  [2496, 2563, 'right', 'grass', 0.85], [2560, 2640, 'left', 'grass', 0.8],
  [2564, 2675, 'right', 'paint'], [2676, 2759, 'right', 'paint', 0.92],
  [2757, 2819, 'left', 'grass', 0.76], [2760, 2895, 'right', 'paved'],
  // Fagnes
  [3037, 3077, 'right', 'grass', 0.76], [3048, 3150, 'left', 'gravel', 0.94],
  [3151, 3227, 'right', 'gravel'], [3228, 3304, 'right', 'gravel', 0.92],
  // Stavelot and Courbe Paul Frere
  [3284, 3357, 'left', 'grass', 0.88], [3358, 3620, 'left', 'gravel'],
  [3390, 3409, 'right', 'grass', 0.76], [3486, 3616, 'right', 'grass', 0.8],
  [3659, 3885, 'left', 'paved', 0.96],
  // Blanchimont
  [4228, 4242, 'left', 'grass', 0.76], [4266, 4317, 'right', 'paint', 0.92],
  [4318, 4401, 'right', 'paint'], [4402, 4432, 'right', 'grass', 0.78],
  // Bus Stop
  [4536, 4577, 'left', 'paved', 0.94], [4578, 4624, 'right', 'paint'],
  [4595, 4642, 'left', 'paved', 0.85], [4635, 4739, 'right', 'paint', 0.96],
];

export const spaKerbs = zones.flatMap(([first, last, side, , width]) =>
  width ? [{ first, last, side, width }] : []);

// Four weights per road row. Feather only the exposed ends of adjacent
// zones, so that no strips of the underlying photograph show between them.
export function runoffWeights(rows: number) {
  const weights = new Uint8Array(rows * 2 * 4);
  const channel = { paved: 0, gravel: 1, grass: 2, paint: 3 };
  for (const [first, last, side, surface] of zones) {
    for (let row = first - 6; row <= last + 6; row++) {
      const index = ((side === 'left' ? 0 : rows) + row) * 4;
      const weight = Math.round(255 * T.MathUtils.smoothstep(Math.min(row - first, last - row), -6, 0));
      const i = index + channel[surface];
      weights[i] = Math.max(weights[i], weight);
    }
  }
  return weights;
}
