// SpaceAB is the same embedded CFF fixture used by textblock_recreate_text_line_width.
// Compile with mxmlc -static-link-runtime-shared-libraries -omit-trace-statements=false Test.as -o test.swf.
package {
    import flash.display.Sprite;
    import flash.events.Event;
    import flash.geom.Rectangle;
    import flash.text.engine.*;

    [SWF(width="1200", height="660", backgroundColor="#244D68", frameRate="120")]
    public class Test extends Sprite {
        [Embed(source="spaceab.swf", fontName="SpaceAB")]
        private var SpaceAB:Class;

        private var holder:Sprite = new Sprite();
        private var line:TextLine;

        public function Test() {
            var fmt:ElementFormat = new ElementFormat(
                new FontDescription("SpaceAB", "normal", "normal", FontLookup.EMBEDDED_CFF),
                20
            );
            var block:TextBlock = new TextBlock(new TextElement("abab", fmt));

            holder.graphics.beginFill(0xaaccff);
            holder.graphics.drawRect(0, 0, 300, 80);
            holder.graphics.endFill();
            addChild(holder);

            line = block.createTextLine(null, TextLine.MAX_LINE_WIDTH);
            line.name = "maxWidthLine";
            line.x = 10;
            line.y = 40;
            holder.addChild(line);
            report("fresh-max");

            var bounds:Rectangle = holder.getRect(holder);
            holder.x = (1200 - bounds.width) / 2;
            trace("CENTER " + holder.x);

            addEventListener(Event.ENTER_FRAME, onFrame);
            for each (var sample:String in [" a", "a ", " ", "abab abab abab abab abab abab"]) {
                var spaces:TextBlock = new TextBlock(new TextElement(sample, fmt));
                var textLine:TextLine = spaces.createTextLine(null, TextLine.MAX_LINE_WIDTH);
                trace("SPACES " + JSON.stringify(sample) + " " + textLine.getRect(textLine));
            }

            var exact:TextBlock = new TextBlock(new TextElement("ab", fmt));
            var exactLine:TextLine = exact.createTextLine(null, 40);
            trace("EXACT " + exactLine.getRect(exactLine));

            var narrow:TextBlock = new TextBlock(new TextElement("abab", fmt));
            var nl:TextLine = narrow.createTextLine(null, 1000);
            trace("FRESH 1000 specified=" + nl.specifiedWidth + " textWidth=" + nl.textWidth +
                " width=" + nl.width + " rect=" + nl.getRect(nl));

            block.content = new TextElement("ab", fmt);
            line = block.recreateTextLine(line, null, TextLine.MAX_LINE_WIDTH);
            report("recreated-max");
        }

        private function onFrame(e:Event):void {
            removeEventListener(Event.ENTER_FRAME, onFrame);
            report("next-frame");
        }

        private function report(label:String):void {
            trace(label + " specified=" + line.specifiedWidth + " textWidth=" + line.textWidth +
                " width=" + line.width + " rect=" + line.getRect(line) +
                " holderRect=" + holder.getRect(holder));
        }
    }
}
