/** Parse export_text splits like "reliability <= 0.40" for path highlighting.
 * @param {string} text
 * @returns {{feature: string, op: string, threshold: number} | null}
 */
export function parseConditionLabel(text) {
  const normalized = text.trim().replace(/\s+/g, ' ');
  const lessOrEqual = normalized.match(/^([\w_]+)\s*<=\s*([\d.eE+-]+)/);
  if (lessOrEqual) return { feature: lessOrEqual[1], op: '<=', threshold: Number(lessOrEqual[2]) };
  const greater = normalized.match(/^([\w_]+)\s*>\s*([\d.eE+-]+)/);
  if (greater) return { feature: greater[1], op: '>', threshold: Number(greater[2]) };
  return null;
}

/**
 * @param {number} left
 * @param {number} right
 * @param {number} [epsilon]
 * @returns {boolean}
 */
export function thresholdNear(left, right, epsilon = 0.025) {
  return Number.isFinite(left) && Number.isFinite(right) && Math.abs(left - right) <= epsilon;
}

/**
 * @param {string | null | undefined} condition
 * @returns {{op: string | null, rest: string} | null}
 */
export function parseAnchorCondition(condition) {
  if (condition == null || typeof condition !== 'string') return null;
  const match = condition.trim().match(/^(<=|>=|==|>|<)\s*(.+)$/);
  if (!match) return { op: null, rest: condition.trim() };
  return { op: match[1], rest: match[2].trim() };
}

/** Match a tree node label against active_path_splits from the backend.
 * @param {string} nodeText
 * @param {{feature: string, threshold: number, went_left: boolean}[] | undefined} splits
 * @returns {boolean | null}
 */
export function conditionOnActivePath(nodeText, splits) {
  if (!splits?.length) return null;
  const parsed = parseConditionLabel(nodeText);
  if (!parsed) return false;
  return splits.some(
    (split) =>
      split.feature === parsed.feature &&
      thresholdNear(split.threshold, parsed.threshold) &&
      ((parsed.op === '<=' && split.went_left) || (parsed.op === '>' && !split.went_left))
  );
}

/**
 * Turn sklearn export_text lines into a nested tree.
 * @param {string[] | undefined} lines
 * @returns {{text: string, children: object[]}[]}
 */
export function parseLogicTree(lines) {
  if (!lines || lines.length === 0) return [];
  const root = [];
  const stack = [{ level: -1, children: root }];
  lines.forEach((line) => {
    const level = (line.match(/\|/g) || []).length;
    const cleanText = line.replace(/[|-]/g, '').trim();
    const node = { text: cleanText, children: [] };
    while (stack.length > 1 && stack[stack.length - 1].level >= level) stack.pop();
    stack[stack.length - 1].children.push(node);
    stack.push({ level, children: node.children });
  });
  return root;
}

export const ANCHOR_OP_READABLE = {
  '<=': 'is less than or equal to',
  '>=': 'is greater than or equal to',
  '>': 'is greater than',
  '<': 'is less than',
  '==': 'equals',
};
