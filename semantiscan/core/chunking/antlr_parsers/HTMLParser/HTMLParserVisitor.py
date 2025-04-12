# Generated from /av/data/repos/semantiscan/grammars/HTMLParser.g4 by ANTLR 4.13.2
from antlr4 import *
if "." in __name__:
    from .HTMLParser import HTMLParser
else:
    from HTMLParser import HTMLParser

# This class defines a complete generic visitor for a parse tree produced by HTMLParser.

class HTMLParserVisitor(ParseTreeVisitor):

    # Visit a parse tree produced by HTMLParser#htmlDocument.
    def visitHtmlDocument(self, ctx:HTMLParser.HtmlDocumentContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by HTMLParser#scriptletOrSeaWs.
    def visitScriptletOrSeaWs(self, ctx:HTMLParser.ScriptletOrSeaWsContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by HTMLParser#htmlElements.
    def visitHtmlElements(self, ctx:HTMLParser.HtmlElementsContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by HTMLParser#htmlElement.
    def visitHtmlElement(self, ctx:HTMLParser.HtmlElementContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by HTMLParser#htmlContent.
    def visitHtmlContent(self, ctx:HTMLParser.HtmlContentContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by HTMLParser#htmlAttribute.
    def visitHtmlAttribute(self, ctx:HTMLParser.HtmlAttributeContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by HTMLParser#htmlChardata.
    def visitHtmlChardata(self, ctx:HTMLParser.HtmlChardataContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by HTMLParser#htmlMisc.
    def visitHtmlMisc(self, ctx:HTMLParser.HtmlMiscContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by HTMLParser#htmlComment.
    def visitHtmlComment(self, ctx:HTMLParser.HtmlCommentContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by HTMLParser#script.
    def visitScript(self, ctx:HTMLParser.ScriptContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by HTMLParser#style.
    def visitStyle(self, ctx:HTMLParser.StyleContext):
        return self.visitChildren(ctx)



del HTMLParser