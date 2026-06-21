package com.glucosense.app

import android.graphics.Color
import android.view.LayoutInflater
import android.view.ViewGroup
import androidx.recyclerview.widget.RecyclerView
import com.glucosense.app.databinding.ItemReadingBinding

class ReadingAdapter(private var readings: List<GlucoseReading>) :
    RecyclerView.Adapter<ReadingAdapter.ViewHolder>() {

    inner class ViewHolder(val binding: ItemReadingBinding) : RecyclerView.ViewHolder(binding.root)

    override fun onCreateViewHolder(parent: ViewGroup, viewType: Int): ViewHolder {
        val binding = ItemReadingBinding.inflate(LayoutInflater.from(parent.context), parent, false)
        return ViewHolder(binding)
    }

    override fun onBindViewHolder(holder: ViewHolder, position: Int) {
        val reading = readings[position]
        holder.binding.apply {
            tvReadingValue.text = reading.value.toString()
            tvReadingTime.text = reading.timestamp
            tvReadingTag.text = reading.tag
            tvTrendIcon.text = reading.trend
            // Color the trend arrow
            tvTrendIcon.setTextColor(when (reading.trend) {
                "↑" -> Color.parseColor("#FFB955")   // Amber for rising
                "↓" -> Color.parseColor("#FFB4AB")   // Red for falling
                else -> Color.parseColor("#53DEA7")  // Teal for stable
            })
        }
    }

    override fun getItemCount() = readings.size

    fun updateData(newReadings: List<GlucoseReading>) {
        readings = newReadings
        notifyDataSetChanged()
    }
}
