package com.glucosense.app

import android.os.Bundle
import android.view.LayoutInflater
import android.view.View
import android.view.ViewGroup
import android.widget.SeekBar
import android.widget.Toast
import androidx.fragment.app.Fragment
import androidx.recyclerview.widget.LinearLayoutManager
import com.glucosense.app.databinding.FragmentAlertsBinding

class AlertsFragment : Fragment() {

    private var _binding: FragmentAlertsBinding? = null
    private val binding get() = _binding!!

    private lateinit var breachAdapter: BreachAdapter

    private val mockBreaches = listOf(
        AlertBreach("Low Glucose Warning", "Today, 2:15 AM", 65, isLow = true),
        AlertBreach("High Glucose Warning", "Yesterday, 8:40 PM", 192, isLow = false),
        AlertBreach("Low Glucose Warning", "Oct 24, 6:30 AM", 68, isLow = true)
    )

    override fun onCreateView(
        inflater: LayoutInflater, container: ViewGroup?,
        savedInstanceState: Bundle?
    ): View {
        _binding = FragmentAlertsBinding.inflate(inflater, container, false)
        return binding.root
    }

    override fun onViewCreated(view: View, savedInstanceState: Bundle?) {
        super.onViewCreated(view, savedInstanceState)
        setupHighAlert()
        setupLowAlert()
        setupDeliveryMethod()
        setupBreachesList()
    }

    private fun setupHighAlert() {
        // Slider range: 120–300, so max = 180 (300-120)
        binding.seekbarHigh.max = 180
        binding.seekbarHigh.progress = 60  // 180 - 120 = 60 → value is 120 + 60 = 180

        binding.tvHighValue.text = "180"
        binding.seekbarHigh.setOnSeekBarChangeListener(object : SeekBar.OnSeekBarChangeListener {
            override fun onProgressChanged(seekBar: SeekBar?, progress: Int, fromUser: Boolean) {
                val value = 120 + progress
                binding.tvHighValue.text = value.toString()
            }
            override fun onStartTrackingTouch(seekBar: SeekBar?) {}
            override fun onStopTrackingTouch(seekBar: SeekBar?) {
                val value = 120 + (seekBar?.progress ?: 0)
                Toast.makeText(requireContext(), "High alert set to $value mg/dL", Toast.LENGTH_SHORT).show()
            }
        })

        binding.switchHighAlert.setOnCheckedChangeListener { _, isChecked ->
            binding.seekbarHigh.isEnabled = isChecked
            binding.tvHighValue.alpha = if (isChecked) 1f else 0.4f
        }
    }

    private fun setupLowAlert() {
        // Slider range: 50–100, so max = 50
        binding.seekbarLow.max = 50
        binding.seekbarLow.progress = 20  // 50 + 20 = 70

        binding.tvLowValue.text = "70"
        binding.seekbarLow.setOnSeekBarChangeListener(object : SeekBar.OnSeekBarChangeListener {
            override fun onProgressChanged(seekBar: SeekBar?, progress: Int, fromUser: Boolean) {
                val value = 50 + progress
                binding.tvLowValue.text = value.toString()
            }
            override fun onStartTrackingTouch(seekBar: SeekBar?) {}
            override fun onStopTrackingTouch(seekBar: SeekBar?) {
                val value = 50 + (seekBar?.progress ?: 0)
                Toast.makeText(requireContext(), "Low alert set to $value mg/dL", Toast.LENGTH_SHORT).show()
            }
        })

        binding.switchLowAlert.setOnCheckedChangeListener { _, isChecked ->
            binding.seekbarLow.isEnabled = isChecked
            binding.tvLowValue.alpha = if (isChecked) 1f else 0.4f
        }
    }

    private fun setupDeliveryMethod() {
        var selectedMethod = "both"

        binding.btnVibrate.setOnClickListener {
            selectedMethod = "vibrate"
            Toast.makeText(requireContext(), "Alerts: Vibrate only", Toast.LENGTH_SHORT).show()
        }
        binding.btnSound.setOnClickListener {
            selectedMethod = "sound"
            Toast.makeText(requireContext(), "Alerts: Sound only", Toast.LENGTH_SHORT).show()
        }
        binding.btnBoth.setOnClickListener {
            selectedMethod = "both"
            Toast.makeText(requireContext(), "Alerts: Vibrate + Sound", Toast.LENGTH_SHORT).show()
        }
    }

    private fun setupBreachesList() {
        breachAdapter = BreachAdapter(mockBreaches)
        binding.rvBreaches.apply {
            layoutManager = LinearLayoutManager(requireContext())
            adapter = breachAdapter
        }

        binding.btnViewAll.setOnClickListener {
            Toast.makeText(requireContext(), "Full breach history coming soon", Toast.LENGTH_SHORT).show()
        }
    }

    override fun onDestroyView() {
        super.onDestroyView()
        _binding = null
    }
}
