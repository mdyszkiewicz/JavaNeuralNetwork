package mattd;

import org.graphstream.graph.Edge;
import org.graphstream.graph.Element;
import org.graphstream.graph.Graph;
import org.graphstream.graph.Node;
import org.graphstream.graph.implementations.SingleGraph;
import org.graphstream.ui.swing_viewer.SwingViewer;
import org.graphstream.ui.view.Viewer;
import org.jspecify.annotations.NonNull;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.util.List;
import java.util.Map;
import java.util.concurrent.Executors;
import java.util.concurrent.ScheduledExecutorService;
import java.util.concurrent.TimeUnit;

public class NeuralNetVisualizer {

    public static final int MIN_GRAY_VALUE_STILL_OK_FOR_BLACK_TEXT = 117;
    public static final int GRAY_LIMIT_BARELY_VISIBLE_ON_WHITE_BACKGROUND = 211;
    public static final int MAX_PIXEL_BRIGHTNESS = 255;
    public static final Logger LOGGER = LoggerFactory.getLogger(NeuralNetVisualizer.class);
    private boolean atLeasOneLayerDone;
    private ScheduledExecutorService scheduler;


    public void visualize(NeuralNetwork neuralNetwork, int updateIntervalMs, ExtraGraphDrawer extraDrawer) {

        Graph graph = new SingleGraph("Neural Network");
        graph.setStrict(false);
        atLeasOneLayerDone = false;
        int assumedHeight = 1024;
        graph.setAttribute("ui.stylesheet", "node { text-background-mode: rounded-box; text-background-color: gray; }");
        graph.setAttribute("ui.antialias");
        //graph.setAttribute("ui.stylesheet", "url('file:///somewhere/on/my/disk/stylehsheet')");
        fillGraph(neuralNetwork, graph, assumedHeight, extraDrawer);

        if (updateIntervalMs!=0){
            scheduler = Executors.newSingleThreadScheduledExecutor();
            System.setProperty("org.graphstream.ui", "swing");
            Viewer viewer = new SwingViewer(graph, Viewer.ThreadingModel.GRAPH_IN_ANOTHER_THREAD);
            viewer.disableAutoLayout();
            viewer.addDefaultView(true);


            Runnable updateGraph = () -> {

                try {
                    this.fillGraph(neuralNetwork, graph, assumedHeight, extraDrawer);
                    LOGGER.debug("Trying to update graph display");
                } catch (Exception e) {
                    throw new RuntimeException(e);
                }
            };
            scheduler.scheduleWithFixedDelay(updateGraph, updateIntervalMs, updateIntervalMs, TimeUnit.MILLISECONDS);
        }
    }

    public void stopUpdates(){
        scheduler.shutdown();
    }


    private void fillGraph(NeuralNetwork neuralNetwork, Graph graph, Integer assumedHeight, ExtraGraphDrawer extraDrawer) {
        atLeasOneLayerDone = false;
        for (Map.Entry<Integer, List<Double>> entry : neuralNetwork.getBiasesAndInputs().entrySet()){
            int currentNeuronNo=0;
            double maxBiasInThisLayer = entry.getValue().stream().max(Double::compare).orElse(100.);
            double minBiasInThisLayer = entry.getValue().stream().min(Double::compare).orElse(0.);
            for (Double bias : entry.getValue()) {
                Integer currentLayerNo = entry.getKey();
                String currentNodeId = createNodeId(currentLayerNo, currentNeuronNo);
                Node node = graph.addNode(currentNodeId);
                node.setAttribute("xy", currentLayerNo*200,
                        (entry.getValue().size()-currentNeuronNo)*Math.round(assumedHeight.doubleValue() /(entry.getValue().size()+1)));
                setElementsNumericLabel(node, bias);
                node.setAttribute("ui.style", "z-index:20; " +
                        "text-background-color: #" + getHtmlColor(bias+Math.abs(minBiasInThisLayer), maxBiasInThisLayer+Math.abs(minBiasInThisLayer), false) + ";");
                if (atLeasOneLayerDone){
                    List<List<Double>> weightsInCurrentLayer = neuralNetwork.getAllWeights().get(currentLayerNo);
                    Double maxWeightInThisLayer = weightsInCurrentLayer.stream()
                            .map(l -> l.stream().max(Double::compare).orElse(100.))
                            .max(Double::compare).orElse(100.);
                    double minWeightInThisLayer = weightsInCurrentLayer.stream()
                            .map(l -> l.stream().min(Double::compare).orElse(-100.))
                            .min(Double::compare).orElse(-100.);
                    int prevLayerNeuronConnection=0;
                    int prevLayerNo = currentLayerNo - 1;
                    for (Double weight : weightsInCurrentLayer.get(currentNeuronNo)){
                        String previousLayerNodeId = createNodeId(prevLayerNo, prevLayerNeuronConnection++);

                       Edge edge = graph.addEdge( String.format("%s-%s", previousLayerNodeId, currentNodeId),
                                previousLayerNodeId, currentNodeId, true);
                        String zIndex = decideOnTheLabeling(weight, maxWeightInThisLayer, edge);
                        edge.setAttribute("ui.style",
                                "text-background-mode: plain; arrow-shape:none; shape: angle; size: 3; " + zIndex
                                        + "fill-color: #" + getHtmlColor(weight + Math.abs(minWeightInThisLayer), maxWeightInThisLayer + Math.abs(minWeightInThisLayer), true) + ";");
                    }
                }
                currentNeuronNo++;
            }

            atLeasOneLayerDone = true;
        }
//        when all layers done - we need to draw the outputs:
        int outNo = 0;
        int lastLayerNo = neuralNetwork.getBiasesAndInputs().size();
        List<Double> outputValues = neuralNetwork.forwardPropagation();
        Double maxOutput = outputValues.stream().max(Double::compare).orElse(Double.MAX_VALUE);
        Double minOutput = outputValues.stream().min(Double::compare).orElse(0.);

        for (Double outputValue : outputValues) {
            String fromNodeId = createNodeId(lastLayerNo,outNo);
            String toNodeId = createNodeId(lastLayerNo+1,outNo);
            Node node = graph.addNode(toNodeId);
            node.setAttribute("xy", (lastLayerNo+1)*200,
                    (outputValues.size()-outNo)*Math.round(assumedHeight.doubleValue() /(outputValues.size()+1)));
            setElementsNumericLabel(node, outputValue);
            node.setAttribute("ui.style", "z-index:20; " +
                    "text-background-color: #" + getHtmlColor(minOutput + outputValue, minOutput + maxOutput, false) + ";");
            Edge edge = graph.addEdge(String.format("%s-%s", fromNodeId, toNodeId), fromNodeId, toNodeId, true);

            edge.setAttribute("ui.style", "arrow-shape:none; ");
            outNo++;
        }
        extraDrawer.drawExtraStuff(neuralNetwork, graph, assumedHeight);
    }

    public interface ExtraGraphDrawer {
        void drawExtraStuff(NeuralNetwork neuralNetwork, Graph graph, Integer graphHeight);
    }

    private @NonNull String decideOnTheLabeling(Double weight, Double maxWeightInThisLayer, Edge edge) {
        if (weight.compareTo(maxWeightInThisLayer *0.90) > 0){
            setElementsNumericLabel(edge, weight);
            return "z-index: 10; ";
        }

        edge.removeAttribute("ui.label");
        return "";

    }

    private void setElementsNumericLabel(Element element, Double weight) {
        element.setAttribute("ui.label", String.format("%1.2f", weight));
    }


    private @NonNull String getHtmlColor(Double currentValue, Double maxValue, boolean dark) {
        double scaled = dark? GRAY_LIMIT_BARELY_VISIBLE_ON_WHITE_BACKGROUND * (1 - currentValue / maxValue) :
                MAX_PIXEL_BRIGHTNESS - (currentValue / maxValue * (MAX_PIXEL_BRIGHTNESS - MIN_GRAY_VALUE_STILL_OK_FOR_BLACK_TEXT));
        String shade = String.format("%02x", Math.toIntExact(Math.round(scaled)));
        if (shade.length() > 2) {
            LOGGER.error("Ups! we got a strange color: {}! Params - currentValue: {}, maxValue: {}, dark: {}", shade, currentValue, maxValue, dark);
            shade = shade.substring(0, 2);
        }
        return  shade + shade + shade;
    }

    private static @NonNull String createNodeId(int layerNo, int nodeNo) {
        return "L" + layerNo + ",N" + nodeNo;
    }


}


