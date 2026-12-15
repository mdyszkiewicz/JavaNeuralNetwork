package mattd;

import org.graphstream.graph.Graph;
import org.graphstream.graph.Node;
import org.jspecify.annotations.NonNull;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.util.Arrays;
import java.util.List;
import java.util.Objects;
import java.util.stream.Collectors;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

public class NeuralNetVisualizerTest {

    public static final int RED = 0;
    public static final int GREEN = 1;
    public static final int BLUE = 2;
    public static final Logger LOGGER = LoggerFactory.getLogger(NeuralNetVisualizerTest.class);
    public static boolean VISUALIZE_LEARNING = false;
    public static boolean VISUALIZE_TESTING = false;
    private NeuralNetVisualizer neuralNetVisualizer;

    private static @NonNull String arrayToStr(Double[] data) {
        return Arrays.stream(data).map(Objects::toString).collect(Collectors.joining(", "));
    }

    @BeforeAll
    static void beforeAll() {
        String property = System.getProperty("display.graph");
        if ("learning".equals(property)) {
            VISUALIZE_LEARNING = true;
        } else if ("testing".equals(property)) {
            VISUALIZE_TESTING = true;
        } else if ("both".equals(property)) {
            VISUALIZE_TESTING = true;
            VISUALIZE_LEARNING = true;
        }
    }

    @Test
    void basicNetworkDisplay() {
        // given
        int numberOfInputs = 3;
        int dataSamples = 10000;
        int testDataSize = 4500;
        int numberOfOutputs = 5;

        NeuralNetwork nn = new NeuralNetwork(Arrays.asList(numberOfInputs, 8, 6, numberOfOutputs));

        Double[][] data = new Double[dataSamples][numberOfInputs];
        Double[][] expectedOut = new Double[dataSamples][numberOfOutputs];
        for (int sampleNo = 0; sampleNo < dataSamples; sampleNo++) {
            for (int chanel = 0; chanel < numberOfInputs; chanel++) {
                data[sampleNo][chanel] = (double) Math.round(Math.random() * 255);
            }
            double C_max = Math.max(Math.max(data[sampleNo][RED],data[sampleNo][GREEN]),data[sampleNo][BLUE]);
            double C_min = Math.min(Math.min(data[sampleNo][RED],data[sampleNo][GREEN]),data[sampleNo][BLUE]);
            double delta = C_max - C_min;

            double hue = getHue(data[sampleNo], C_max, delta);
            expectedOut[sampleNo][0] = 1 - (hue < 30 ? (15 + hue) : Math.abs(345 - hue)) / 360; // is in red area - middle in 345
            expectedOut[sampleNo][1] = 1 - Math.abs(60 - hue) / 360; // is in yellow area - middle: 60
            expectedOut[sampleNo][2] = 1 - Math.abs(125 - hue) / 360; // is in green area - middle: 125
            expectedOut[sampleNo][3] = 1 - Math.abs(210 - hue) / 360; // is in blue area - middle: 210
            expectedOut[sampleNo][4] = 1 - Math.abs(280 - hue) / 360; // is in purple area - middle: 280

            expectedOut[sampleNo][0] = hue >= 300 || hue < 30 ? expectedOut[sampleNo][0] : 0.; // is in red area - middle in 345
            expectedOut[sampleNo][1] = hue >= 30 && hue < 90 ? expectedOut[sampleNo][1] : 0.; // is in yellow area - middle: 60
            expectedOut[sampleNo][2] = hue >= 90 && hue < 160 ? expectedOut[sampleNo][2] : 0.; // is in green area - middle: 125
            expectedOut[sampleNo][3] = hue >= 160 && hue < 260 ? expectedOut[sampleNo][3] : 0.; // is in blue area - middle: 210
            expectedOut[sampleNo][4] = hue >= 260 && hue < 300 ? expectedOut[sampleNo][4] : 0.; // is in purple area - middle: 280
        }

        if (VISUALIZE_LEARNING) {
            neuralNetVisualizer = new NeuralNetVisualizer();
            neuralNetVisualizer.visualize(nn, 500, new ExtraGraphColorCategoriesDrawer());
        }

        int randomDataStart = (int) Math.floor(Math.random() * (dataSamples - testDataSize));
        // when
        nn.train(Arrays.copyOfRange(data, randomDataStart, randomDataStart + testDataSize),
                Arrays.copyOfRange(expectedOut, randomDataStart, randomDataStart + testDataSize),
                30000, 0.2, 100);

        if (VISUALIZE_LEARNING) {
            neuralNetVisualizer.stopUpdates();
        }
        //then
        if (VISUALIZE_TESTING) {
            neuralNetVisualizer = new NeuralNetVisualizer();
            neuralNetVisualizer.visualize(nn, 20, new ExtraGraphColorCategoriesDrawer());
        }
        int middleOfData = (int) Math.floor(Integer.valueOf(dataSamples).doubleValue() / 2);
        int testDataBegin = randomDataStart > middleOfData ? middleOfData : 0;
        LOGGER.info("Starting to test from {} (half will be tested)", testDataBegin);

        Integer errorCount = 0;

        StringBuilder errors = new StringBuilder();

        int tested = 0;
        for (int i = testDataBegin; i < testDataBegin + middleOfData; i++) {
            nn.setInput(Arrays.asList(data[i]));
            List<Double> networkOutput = nn.forwardPropagation();
            Double[] expectedOutput = expectedOut[i];
            assertEquals(expectedOutput.length, networkOutput.size()); // well at least that should be true ;)

            Double maxOutput = Double.MIN_VALUE;
            int maxOutputsIndex = -1;
            for (int j = 0; j < networkOutput.size(); j++) {
                if (maxOutput.compareTo(networkOutput.get(j)) < 0) {
                    maxOutputsIndex = j;
                    maxOutput = networkOutput.get(j);
                }
            }
            double C_max = Math.max(Math.max(data[i][RED], data[i][GREEN]), data[i][BLUE]);
            double C_min = Math.min(Math.min(data[i][RED], data[i][GREEN]), data[i][BLUE]);
            double delta = C_max - C_min;
            double hue = getHue(data[i], C_max, delta);
            int expectedClassification = -1;
            if (hue >= 300 || hue < 30) {
                expectedClassification = 0; // is in red area
            } else if (hue >= 30 && hue < 90) {
                expectedClassification = 1;
            } else if (hue >= 90 && hue < 160) {
                expectedClassification = 2;
            } else if (hue >= 160 && hue < 260) {
                expectedClassification = 3;
            } else if (hue >= 260 && hue < 300) {
                expectedClassification = 4;
            }
            if (expectedClassification != maxOutputsIndex) {
                errorCount++;
                errors.append("\n").append("We expected the color ").append(i)
                        .append(" (").append(arrayToStr(data[i])).append(" - hue: ").append(hue)
                        .append(") to be classified as class ").append(expectedClassification).append(" but was ")
                        .append(maxOutputsIndex).append(". Network returned: ")
                        .append(arrayToStr(networkOutput.toArray(new Double[0])));
            }
            try {
                Thread.sleep(5);
            } catch (InterruptedException e) {
                throw new RuntimeException(e);
            }

            tested++;
        }
        assertTrue(errorCount.doubleValue() / tested < 0.05, "We got more than 5% of errors ("
                + errorCount + " out of " + tested + " tested). The following were bad: " + errors);
        LOGGER.info("We got {} error percentage ({} out of {} tested samples).",
                100 * errorCount.doubleValue() / tested, errorCount, tested);
        LOGGER.debug("The following were bad: {}", errors);

        if (VISUALIZE_TESTING) {
            neuralNetVisualizer.stopUpdates();
        }
    }

    private double getHue(Double[] datum, double c_max, double delta) {
        if (Double.compare(delta, 0.0) == 0){
            return 0;
        } else if (Double.compare(c_max, datum[RED])==0){
            return 60 * (((datum[GREEN] - datum[BLUE])/delta) % 6);
        }
        else if (Double.compare(c_max, datum[GREEN])==0){
            return 60 * (((datum[BLUE] - datum[RED])/delta) + 2);
        } else {
            return 60 * (((datum[RED] - datum[GREEN])/delta) + 4);
        }
    }

    private static class ExtraGraphColorCategoriesDrawer implements NeuralNetVisualizer.ExtraGraphDrawer {
        private boolean categoriesDrawn = false;

        @Override
        public void drawExtraStuff(NeuralNetwork neuralNetwork, Graph graph, Integer graphHeight) {
            List<Double> inputs = neuralNetwork.getBiasesAndInputs().get(1);
            String htmlColor = inputs.stream().map(d -> String.format("%02x", Math.min(d.intValue(), 255))).collect(Collectors.joining());
            Node node = graph.addNode("input-representation-extra-label");
            node.setAttribute("xy", 50, graphHeight / 2 + 40);
            node.setAttribute("ui.label", "INPUT:");
            node.setAttribute("ui.style", "fill-mode: none;");
            node = graph.addNode("input-representation");
            double luminance = 0.299 * inputs.get(0) + 0.587 * inputs.get(1) + 0.114 * inputs.get(2);
            node.setAttribute("xy", 50, graphHeight / 2);
            node.setAttribute("ui.label", "#" + htmlColor);
            node.setAttribute("ui.style", "fill-mode: plain; fill-color: #" + htmlColor + ";" +
                    "text-background-mode: plain; text-alignment: under; text-background-color: #" + htmlColor + ";"
                    + "text-color: " + (luminance < 186 ? "white" : "black") + ";");

            if (!categoriesDrawn) {
                List<String> categories = Arrays.asList("RED", "YELL-ORANGE", "GREEN", "BLUE", "PURPLE");
                List<String> backgrounds = Arrays.asList("FF0000", "FFAE00", "09FF00", "006FFF", "B426FF");

                int outNo = 0;
                for (String category : categories) {
                    node = graph.addNode("CAT-" + category);
                    node.setAttribute("xy", (6) * 200,
                            (categories.size() - outNo) * Math.round(graphHeight.doubleValue() / (categories.size() + 1)));
                    node.setAttribute("ui.label", category);
                    node.setAttribute("ui.style", "fill-mode: plain; fill-color: #" + backgrounds.get(outNo) + ";" +
                            "text-background-mode: plain; text-background-color: #" + backgrounds.get(outNo) + ";");
                    outNo++;
                }
                categoriesDrawn = true;
            }
        }
    }
}
