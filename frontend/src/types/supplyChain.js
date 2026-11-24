/**
 * @typedef {object} SupplierRow
 * @property {number} part_id
 * @property {string} [part_name]
 * @property {string} supplier_name
 * @property {number} price
 * @property {number} reliability
 * @property {number} lead_time_days
 * @property {number} country_risk
 * @property {number} [co2_per_unit]
 * @property {number} [discount_percent]
 * @property {number} [discount_threshold]
 * @property {string} [norm_system]
 * @property {string} [tech_stack]
 * @property {number} [lat]
 * @property {number} [lng]
 */

/**
 * @typedef {object} CalculatorResult
 * @property {number} total_cost
 * @property {number} [total_co2]
 * @property {number} [max_lead_time]
 */

/**
 * @typedef {object} JudgeResult
 * @property {number} risk_score
 * @property {number} [risk_score_exact]
 * @property {string} [status]
 */

/**
 * @typedef {object} EvaluationResult
 * @property {CalculatorResult} [calculator]
 * @property {JudgeResult} [judge]
 * @property {Record<string, number>} [features]
 * @property {SupplierRow[]} [recommended_selection]
 */

/**
 * @typedef {object} GuideLocalResult
 * @property {string} [error]
 * @property {number} [focus_part_id]
 * @property {object} [counterfactual]
 * @property {object} [weak_link]
 * @property {Record<string, object>} [forces_by_part]
 */

/**
 * @typedef {object} GuideGlobalResult
 * @property {string} [error]
 * @property {object} [forces]
 * @property {object} [rules]
 * @property {{rows?: object[]}} [rules]
 * @property {object[]} [prototypes]
 */

/**
 * @typedef {object} SettingsPayload
 * @property {object} data
 * @property {string} raw
 */

export {};
