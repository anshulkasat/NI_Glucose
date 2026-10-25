package com.glucosense.app

import android.graphics.Color
import android.os.Bundle
import android.view.LayoutInflater
import android.view.View
import android.view.ViewGroup
import android.widget.Toast
import androidx.fragment.app.Fragment
import androidx.navigation.fragment.findNavController
import com.github.mikephil.charting.data.Entry
import com.github.mikephil.charting.data.LineData
import com.github.mikephil.charting.data.LineDataSet
import com.glucosense.app.databinding.FragmentDashboardBinding

class DashboardFragment : Fragment() {

    private var _binding: FragmentDashboardBinding? = null
    private val binding get() = _binding!!

    // Mock glucose readings — will be replaced by TFLite model output later
    private val mockReadings = listOf(
        Entry(0f, 95f), Entry(1f, 105f), Entry(2f, 115f),
        Entry(3f, 130f), Entry(4f, 125f), Entry(5f, 110f),
        Entry(6f, 108f), Entry(7f, 112f), Entry(8f, 110f)
    )

    override fun onCreateView(
        inflater: LayoutInflater, container: ViewGroup?,
        savedInstanceState: Bundle?
    ): View {
        _binding = FragmentDashboardBinding.inflate(inflater, container, false)
        return binding.root
    }

    override fun onViewCreated(view: View, savedInstanceState: Bundle?) {
        super.onViewCreated(view, savedInstanceState)
        setupSparklineChart()
        setupQuickActions()
    }

    private fun setupSparklineChart() {
        val dataSet = LineDataSet(mockReadings, "").apply {
            color = Color.parseColor("#1DB985")
            setDrawCircles(false)
            setDrawValues(false)
            lineWidth = 2.5f
            mode = LineDataSet.Mode.CUBIC_BEZIER
            setDrawFilled(true)
            fillColor = Color.parseColor("#1DB985")
            fillAlpha = 25
        }

        binding.sparklineChart.apply {
            data = LineData(dataSet)
            setBackgroundColor(Color.TRANSPARENT)
            setDrawGridBackground(false)
            description.isEnabled = false
            legend.isEnabled = false
            axisLeft.isEnabled = false
            axisRight.isEnabled = false
            xAxis.isEnabled = false
            isDoubleTapToZoomEnabled = false
            setPinchZoom(false)
            setTouchEnabled(false)
            invalidate()
        }
    }

    private fun setupQuickActions() {
        binding.btnHistory.setOnClickListener {
            findNavController().navigate(R.id.historyFragment)
        }
        binding.btnCalibrate.setOnClickListener {
            Toast.makeText(requireContext(), "Calibration coming soon", Toast.LENGTH_SHORT).show()
        }
        binding.btnAlerts.setOnClickListener {
            findNavController().navigate(R.id.alertsFragment)
        }
        binding.btnExport.setOnClickListener {
            Toast.makeText(requireContext(), "Export coming soon", Toast.LENGTH_SHORT).show()
        }
    }

    override fun onDestroyView() {
        super.onDestroyView()
        _binding = null
    }
}
