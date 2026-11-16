/*
 * RMPJ
 * ImageJ plugin for rotational morphological processing.
 * Copyright (C) 2026 Giacomo Amadio
 *
 * This program is free software: you can redistribute it and/or
 * modify it under the terms of the GNU General Public License as
 * published by the Free Software Foundation, either version 3 of the
 * License, or (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful, but
 * WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
 * General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program.  If not, see
 * <http://www.gnu.org/licenses/>.
 */

import ij.IJ;
import java.util.*;

// Note: this file targets Java 8 to match ImageJ's minimum JVM requirement.

/**
 * Millisecond-precision benchmark timer for RMPJ algorithm steps.
 *
 * <p>This class is an addition to the original RMPJ plugin by Yoshitaka Kimori,
 * developed to measure and compare the performance of the Java implementation
 * against a CUDA port of the same algorithm.
 *
 * <p>Labels prefixed with {@link #SETUP} are classified as "setup" overhead
 * (non-essential for kernel comparison). All other labels are classified as
 * "kernel" - the essential RMP computation that will be compared against a
 * CUDA implementation.
 *
 * <p>Usage:
 * <pre>
 *   ProcTimer timer = new ProcTimer();
 *   timer.measure("Erosion", () -> doErosion());
 *   timer.report("image.tif", "White top-hat", 512, 512, 8, 3);
 * </pre>
 *
 * <p>Repeated {@link #measure} calls on the same label <em>accumulate</em>
 * the elapsed times, making it safe to call inside a loop (e.g. per-rotation
 * steps inside RMP).
 *
 * @author Giacomo Amadio
 */
public class ProcTimer {

   /**
    * Prefix that marks a label as belonging to the <em>setup</em> phase.
    * Steps tagged with this prefix are tracked but excluded from the kernel
    * total in the timing report.
    */
   public static final String SETUP = "[SETUP] ";

   /**
    * A disabled timer whose {@code measure} and {@code report} methods are
    * all no-ops. Assign this to {@link BaseParameter#timer} (or leave the
    * default) when timing is not needed - call sites never have to
    * null-check the timer reference.
    */
   public static final ProcTimer NO_OP = new ProcTimer() {
      @Override public void measure(String label, Runnable operation) {}
      @Override public void report(String imageTitle, String filterName,
                                   int imgW, int imgH, int rdN, int seSize) {}
   };

   // Insertion-ordered maps so the report prints steps in call order.
   private final Map<String, Long> startTimes = new LinkedHashMap<>();
   private final Map<String, Long> totalNs = new LinkedHashMap<>();
   private final Map<String, Integer> callCounts = new LinkedHashMap<>();
   private final List<String> labelOrder = new ArrayList<>();

   // Java-8-compatible replacements for String.repeat
   private static final String LINE_EQ = buildLine('=', 76);
   private static final String LINE_DASH = buildLine('-', 76);

   private static final int STEP_WIDTH = 37;
   private static final int PHASE_WIDTH = 8;
   private static final int TIME_WIDTH = 11;
   private static final int CALLS_WIDTH = 7;

   /** Builds a string of {@code n} copies of character {@code c}. */
   private static String buildLine(char c, int n) {
      char[] buf = new char[n];
      Arrays.fill(buf, c);
      return new String(buf);
   }

   /**
    * Begin (or restart) the timer for {@code label}.
    * If the label has not been seen before it is registered automatically.
    *
    * @param label name of the step (use {@link #SETUP} prefix for overhead)
    */
   private void start(String label) {
      if (!totalNs.containsKey(label)) {
         labelOrder.add(label);
         totalNs.put(label, 0L);
         callCounts.put(label, 0);
      }
      startTimes.put(label, System.nanoTime());
   }

   /**
    * Stop the timer for {@code label} and add the elapsed time to its
    * accumulator. Calling {@code stop} for a label that was never started
    * is a no-op.
    *
    * @param label name of the step passed to the matching {@link #start}
    */
   private void stop(String label) {
      Long t0 = startTimes.remove(label);
      if (t0 == null) return;
      long elapsed = System.nanoTime() - t0;
      totalNs.put(label, totalNs.get(label) + elapsed);
      callCounts.put(label, callCounts.get(label) + 1);
   }

   /**
    * Time a single operation: starts the timer, runs {@code operation},
    * then stops the timer - even if the operation throws.
    * The label appears only once, so start/stop can never be mismatched.
    *
    * @param label     name of the step
    * @param operation the work to measure
    */
   public void measure(String label, Runnable operation) {
      start(label);
      try {
         operation.run();
      } finally {
         stop(label);
      }
   }

   /**
    * Print a timing report to the ImageJ Log window.
    *
    * <p>The report separates SETUP overhead from the KERNEL steps and
    * shows totals for each phase.
    *
    * @param imageTitle title of the processed image
    * @param filterName name of the morphological filter that was applied
    * @param imgW       actual image width in pixels (realImgSizeX)
    * @param imgH       actual image height in pixels (realImgSizeY)
    * @param rdN        number of rotations used (RDN parameter)
    * @param seSize     structuring-element size
    */
   public void report(String imageTitle, String filterName, int imgW, int imgH, int rdN, int seSize) {
      IJ.log(LINE_EQ);
      IJ.log(filterName + " | " + imageTitle
         + " | " + imgW + "x" + imgH + " px"
         + " | SE=" + seSize
         + " | rotations=" + rdN);
      IJ.log(LINE_EQ);
      IJ.log("  " + String.format("%-" + STEP_WIDTH + "s", "Step")
         + String.format("%-" + PHASE_WIDTH + "s", "Phase")
         + String.format("%" + TIME_WIDTH + "s", "Total(ms)")
         + String.format("%" + TIME_WIDTH + "s", "Avg(ms)")
         + String.format("%" + CALLS_WIDTH + "s", "Calls"));
      IJ.log("  " + LINE_DASH);

      long kernelTotalNs = 0L;
      long setupTotalNs = 0L;

      for (String label : labelOrder) {
         long ns = totalNs.get(label);
         int count = callCounts.get(label);
         double totMs = ns / 1_000_000.0;
         double avgMs = totMs / count;
         boolean isSetup = label.startsWith(SETUP);
         String display = isSetup ? label.substring(SETUP.length()) : label;
         String phase = isSetup ? "SETUP" : "KERNEL";
         IJ.log("  " + String.format("%-" + STEP_WIDTH + "s", display)
            + String.format("%-" + PHASE_WIDTH + "s", phase)
            + String.format("%" + TIME_WIDTH + ".3f", totMs)
            + String.format("%" + TIME_WIDTH + ".3f", avgMs)
            + String.format("%" + CALLS_WIDTH + "d", count));
         if (isSetup) setupTotalNs += ns;
         else kernelTotalNs += ns;
      }

      IJ.log("  " + LINE_DASH);
      IJ.log("  " + String.format("%-" + STEP_WIDTH + "s", "SETUP  subtotal")
         + String.format("%-" + PHASE_WIDTH + "s", "")
         + String.format("%" + TIME_WIDTH + ".3f", setupTotalNs / 1_000_000.0));
      IJ.log("  " + String.format("%-" + STEP_WIDTH + "s", "KERNEL subtotal")
         + String.format("%-" + PHASE_WIDTH + "s", "")
         + String.format("%" + TIME_WIDTH + ".3f", kernelTotalNs / 1_000_000.0));
      IJ.log(LINE_EQ);
   }
}
