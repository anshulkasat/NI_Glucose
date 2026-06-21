package com.glucosense.app

import android.animation.AnimatorSet
import android.animation.ObjectAnimator
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.view.LayoutInflater
import android.view.View
import android.view.ViewGroup
import androidx.fragment.app.Fragment
import androidx.navigation.fragment.findNavController
import com.glucosense.app.databinding.FragmentSplashBinding

class SplashFragment : Fragment() {

    private var _binding: FragmentSplashBinding? = null
    private val binding get() = _binding!!

    override fun onCreateView(
        inflater: LayoutInflater, container: ViewGroup?,
        savedInstanceState: Bundle?
    ): View {
        _binding = FragmentSplashBinding.inflate(inflater, container, false)
        return binding.root
    }

    override fun onViewCreated(view: View, savedInstanceState: Bundle?) {
        super.onViewCreated(view, savedInstanceState)
        startRingAnimations()
        Handler(Looper.getMainLooper()).postDelayed({
            if (isAdded) {
                findNavController().navigate(R.id.action_splash_to_login)
            }
        }, 2500)
    }

    private fun startRingAnimations() {
        // Ring pulse animations
        fun pulseRing(v: View, startScale: Float, endScale: Float, delay: Long): AnimatorSet {
            val sx = ObjectAnimator.ofFloat(v, "scaleX", startScale, endScale, startScale)
            val sy = ObjectAnimator.ofFloat(v, "scaleY", startScale, endScale, startScale)
            listOf(sx, sy).forEach { it.duration = 2200; it.repeatCount = ObjectAnimator.INFINITE; it.startDelay = delay }
            return AnimatorSet().also { it.playTogether(sx, sy); it.start() }
        }
        pulseRing(binding.ring1, 0.85f, 1.05f, 0L)
        pulseRing(binding.ring2, 0.88f, 1.04f, 300L)
        pulseRing(binding.ring3, 0.92f, 1.03f, 600L)

        // Fade in logo
        binding.logoContainer.animate()
            .alpha(1f)
            .setDuration(800)
            .setStartDelay(200)
            .start()
    }

    override fun onDestroyView() {
        super.onDestroyView()
        _binding = null
    }
}
