package com.glucosense.app

data class GlucoseReading(
    val value: Int,
    val timestamp: String,
    val tag: String,          // "After Meal", "Routine", "Exercise"
    val trend: String         // "→", "↑", "↓"
)

data class AlertBreach(
    val type: String,         // "Low Glucose Warning" or "High Glucose Warning"
    val timestamp: String,
    val value: Int,
    val isLow: Boolean        // true = red, false = amber
)
