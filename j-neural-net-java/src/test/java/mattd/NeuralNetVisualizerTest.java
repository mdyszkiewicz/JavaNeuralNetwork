package mattd;

import org.junit.jupiter.api.Disabled;
import org.junit.jupiter.api.Test;
import org.slf4j.LoggerFactory;

import java.util.Arrays;
import java.util.List;

import static org.junit.jupiter.api.Assertions.assertEquals;

public class NeuralNetVisualizerTest {

    public static final int RED = 0;
    public static final int GREEN = 1;
    public static final int BLUE = 2;

    @Test
   @Disabled
    void basicNetworkDisplay() {
        // given
        int numberOfInputs = 3;
        int dataSamples = 10000;
        int testDataSize = 2500;
        int numberOfOutputs = 7;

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

            expectedOut[sampleNo][0] = C_max/255; // value
            expectedOut[sampleNo][1] = (Double.compare(C_max, 0.0) == 0 ? 0 : delta / C_max)/255; // saturation
            expectedOut[sampleNo][2] = getHue(data[sampleNo], C_max, delta)/360; // hue
            expectedOut[sampleNo][3] = 0.2126 * linearized(data[sampleNo][RED])+0.7152*linearized(data[sampleNo][GREEN])
                    +0.0722*linearized(data[sampleNo][BLUE]); //  relative luminance
            double K = 1 - C_max;
            expectedOut[sampleNo][4] = ((1 - data[sampleNo][RED] - K) / (1 - K))/255; // C
            expectedOut[sampleNo][5] = ((1 - data[sampleNo][GREEN] - K) / (1 - K))/255; // M
            expectedOut[sampleNo][6] = ((1 - data[sampleNo][BLUE] - K) / (1 - K))/255; // Y
        }

        NeuralNetVisualizer neuralNetVisualizer = new NeuralNetVisualizer();
        neuralNetVisualizer.visualize(nn, 500);

        int randomDataStart = (int) Math.floor(Math.random() * (dataSamples - testDataSize));
        // when
        nn.train(Arrays.copyOfRange(data, randomDataStart, randomDataStart + testDataSize),
                Arrays.copyOfRange(expectedOut, randomDataStart, randomDataStart + testDataSize),
                250, 1.0, 100);


        neuralNetVisualizer.stopUpdates();

        //then
        int middleOfTestData = (int) Math.floor(Integer.valueOf(testDataSize).doubleValue() / 2);
        int testDataBegin = randomDataStart > middleOfTestData ? middleOfTestData : 0;
        LoggerFactory.getLogger(NeuralNetVisualizerTest.class).info("Starting to test from {} (half will be tested)",testDataBegin);
        for (int i = testDataBegin; i < testDataBegin + middleOfTestData; i++) {
            nn.setInput(Arrays.asList(data[i]));
            List<Double> output = nn.forwardPropagation();
            Double[] expectedOutput = expectedOut[i];
            assertEquals(expectedOutput.length, output.size());
            for (int j = 0; j < expectedOut.length; j++) {
                assertEquals(expectedOutput[j], output.get(j), 0.1 ,"At test data "+i+" for output number "+j+" the difference is too big");
            }
        }

    }

    private double linearized(double colorValue) {
        Double c = colorValue / 255;
        return c.compareTo(0.04045) > 0 ? Math.pow((c+0.055)/1.055,2.4): c/12.92;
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
}
