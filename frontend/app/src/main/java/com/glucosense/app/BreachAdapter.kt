package com.glucosense.app

import android.graphics.Color
import android.view.LayoutInflater
import android.view.ViewGroup
import androidx.recyclerview.widget.RecyclerView
import com.glucosense.app.databinding.ItemBreachBinding

class BreachAdapter(private var breaches: List<AlertBreach>) :
    RecyclerView.Adapter<BreachAdapter.ViewHolder>() {

    inner class ViewHolder(val binding: ItemBreachBinding) : RecyclerView.ViewHolder(binding.root)

    override fun onCreateViewHolder(parent: ViewGroup, viewType: Int): ViewHolder {
        val binding = ItemBreachBinding.inflate(LayoutInflater.from(parent.context), parent, false)
        return ViewHolder(binding)
    }

    override fun onBindViewHolder(holder: ViewHolder, position: Int) {
        val breach = breaches[position]
        holder.binding.apply {
            tvBreachType.text = breach.type
            tvBreachTime.text = breach.timestamp
            tvBreachValue.text = breach.value.toString()

            val color = if (breach.isLow) Color.parseColor("#FFB4AB") else Color.parseColor("#FFB955")
            breachIndicator.setBackgroundColor(color)
            tvBreachIcon.setTextColor(color)
            tvBreachValue.setTextColor(color)
        }
    }

    override fun getItemCount() = breaches.size

    fun updateData(newBreaches: List<AlertBreach>) {
        breaches = newBreaches
        notifyDataSetChanged()
    }
}
