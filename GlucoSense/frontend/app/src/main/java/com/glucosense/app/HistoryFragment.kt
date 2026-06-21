package com.glucosense.app

import android.graphics.Color
import android.os.Bundle
import android.view.LayoutInflater
import android.view.View
import android.view.ViewGroup
import androidx.fragment.app.Fragment
import androidx.recyclerview.widget.LinearLayoutManager
import com.github.mikephil.charting.components.LimitLine
import com.github.mikephil.charting.components.YAxis
import com.github.mikephil.charting.data.Entry
import com.github.mikephil.charting.data.LineData
import com.github.mikephil.charting.data.LineDataSet
import com.glucosense.app.databinding.FragmentHistoryBinding

class HistoryFragment : Fragment() {

    private var _binding: FragmentHistoryBinding? = null
    private val binding get() = _binding!!

    private lateinit var readingAdapter: ReadingAdapter

    // Mock 24H data — will be replaced by Room DB data later
    private val readings24h = listOf(
        GlucoseReading(98, "12:00 AM", "Routine", "→"),
        GlucoseReading(85, "3:00 AM", "Routine", "↓"),
        GlucoseReading(92, "6:00 AM", "Routine", "→"),
        GlucoseReading(140, "9:00 AM", "After Meal", "↑"),
        GlucoseReading(118, "12:00 PM", "After Meal", "↓"),
        GlucoseReading(105, "3:00 PM", "Routine", "→"),
        GlucoseReading(85, "4:10 PM", "Routine", "↓"),
        GlucoseReading(140, "1:30 PM", "After Meal", "↑"),
        GlucoseReading(105, "6:45 PM", "After Meal", "→"),
        GlucoseReading(110, "9:00 PM", "Routine", "→")
    )

    private val chartEntries24h = listOf(
        Entry(0f, 98f), Entry(1f, 85f), Entry(2f, 92f),
        Entry(3f, 140f), Entry(4f, 118f), Entry(5f, 105f),
        Entry(6f, 85f), Entry(7f, 140f), Entry(8f, 105f), Entry(9f, 110f)
    )

    override fun onCreateView(
        inflater: LayoutInflater, container: ViewGroup?,
        savedInstanceState: Bundle?
    ): View {
        _binding = FragmentHistoryBinding.inflate(inflater, container, false)
        return binding.root
    }

    override fun onViewCreated(view: View, savedInstanceState: Bundle?) {
        super.onViewCreated(view, savedInstanceState)
        setupChart()
        setupReadingsList()
        setupTimeRangeButtons()
    }

    private fun setupChart() {
        val dataSet = LineDataSet(chartEntries24h, "Glucose").apply {
            color = Color.parseColor("#53DEA7")
            setDrawCircles(false)
            setDrawValues(false)
            lineWidth = 2.5f
            mode = LineDataSet.Mode.CUBIC_BEZIER
            setDrawFilled(true)
            fillColor = Color.parseColor("#53DEA7")
            fillAlpha = 20
        }

        // Zone limit lines
        val highLine = LimitLine(180f, "High").apply {
            lineColor = Color.parseColor("#FFB955")
            lineWidth = 1f
            enableDashedLine(10f, 5f, 0f)
            labelPosition = LimitLine.LimitLabelPosition.RIGHT_TOP
            textColor = Color.parseColor("#FFB955")
            textSize = 10f
        }
        val lowLine = LimitLine(70f, "Low").apply {
            lineColor = Color.parseColor("#FFB4AB")
            lineWidth = 1f
            enableDashedLine(10f, 5f, 0f)
            labelPosition = LimitLine.LimitLabelPosition.RIGHT_BOTTOM
            textColor = Color.parseColor("#FFB4AB")
            textSize = 10f
        }

        binding.historyChart.apply {
            data = LineData(dataSet)
            setBackgroundColor(Color.parseColor("#1D2021"))
            setDrawGridBackground(false)
            description.isEnabled = false
            legend.isEnabled = false

            axisLeft.apply {
                addLimitLine(highLine)
                addLimitLine(lowLine)
                textColor = Color.parseColor("#BBCAC0")
                axisLineColor = Color.parseColor("#3D4A42")
                gridColor = Color.parseColor("#1AFFFFFF")
                axisMinimum = 40f
                axisMaximum = 260f
            }
            axisRight.isEnabled = false
            xAxis.apply {
                textColor = Color.parseColor("#BBCAC0")
                gridColor = Color.parseColor("#1AFFFFFF")
                axisLineColor = Color.parseColor("#3D4A42")
                position = com.github.mikephil.charting.components.XAxis.XAxisPosition.BOTTOM
            }
            isDoubleTapToZoomEnabled = false
            animateX(800)
            invalidate()
        }

        // Update stats
        val avg = chartEntries24h.map { it.y }.average().toInt()
        val min = chartEntries24h.minOf { it.y }.toInt()
        val max = chartEntries24h.maxOf { it.y }.toInt()
        val inRange = chartEntries24h.count { it.y in 70f..180f }
        val tir = (inRange * 100 / chartEntries24h.size)

        binding.tvAvgGlucose.text = avg.toString()
        binding.tvMin.text = min.toString()
        binding.tvMax.text = max.toString()
        binding.tvTir.text = "$tir%"
        binding.progressTir.progress = tir
    }

    private fun setupReadingsList() {
        readingAdapter = ReadingAdapter(readings24h.sortedByDescending { it.timestamp })
        binding.rvReadings.apply {
            layoutManager = LinearLayoutManager(requireContext())
            adapter = readingAdapter
        }
    }

    private fun setupTimeRangeButtons() {
        // Visual selection state (all use same mock data for now)
        listOf(binding.btn3h, binding.btn7d, binding.btn30d).forEach { btn ->
            btn.setOnClickListener {
                // Re-use same data; in a real app you'd filter by time range
                setupChart()
            }
        }
        binding.btn24h.setOnClickListener { setupChart() }
    }

    override fun onDestroyView() {
        super.onDestroyView()
        _binding = null
    }
}
