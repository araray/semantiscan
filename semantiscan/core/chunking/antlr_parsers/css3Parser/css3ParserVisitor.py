# Generated from /av/data/repos/semantiscan/grammars/css3Parser.g4 by ANTLR 4.13.2
from antlr4 import *
if "." in __name__:
    from .css3Parser import css3Parser
else:
    from css3Parser import css3Parser

# This class defines a complete generic visitor for a parse tree produced by css3Parser.

class css3ParserVisitor(ParseTreeVisitor):

    # Visit a parse tree produced by css3Parser#stylesheet.
    def visitStylesheet(self, ctx:css3Parser.StylesheetContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by css3Parser#goodCharset.
    def visitGoodCharset(self, ctx:css3Parser.GoodCharsetContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by css3Parser#badCharset.
    def visitBadCharset(self, ctx:css3Parser.BadCharsetContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by css3Parser#goodImport.
    def visitGoodImport(self, ctx:css3Parser.GoodImportContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by css3Parser#badImport.
    def visitBadImport(self, ctx:css3Parser.BadImportContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by css3Parser#goodNamespace.
    def visitGoodNamespace(self, ctx:css3Parser.GoodNamespaceContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by css3Parser#badNamespace.
    def visitBadNamespace(self, ctx:css3Parser.BadNamespaceContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by css3Parser#namespacePrefix.
    def visitNamespacePrefix(self, ctx:css3Parser.NamespacePrefixContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by css3Parser#media.
    def visitMedia(self, ctx:css3Parser.MediaContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by css3Parser#mediaQueryList.
    def visitMediaQueryList(self, ctx:css3Parser.MediaQueryListContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by css3Parser#mediaQuery.
    def visitMediaQuery(self, ctx:css3Parser.MediaQueryContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by css3Parser#mediaType.
    def visitMediaType(self, ctx:css3Parser.MediaTypeContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by css3Parser#mediaExpression.
    def visitMediaExpression(self, ctx:css3Parser.MediaExpressionContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by css3Parser#mediaFeature.
    def visitMediaFeature(self, ctx:css3Parser.MediaFeatureContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by css3Parser#page.
    def visitPage(self, ctx:css3Parser.PageContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by css3Parser#pseudoPage.
    def visitPseudoPage(self, ctx:css3Parser.PseudoPageContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by css3Parser#selectorGroup.
    def visitSelectorGroup(self, ctx:css3Parser.SelectorGroupContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by css3Parser#selector.
    def visitSelector(self, ctx:css3Parser.SelectorContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by css3Parser#combinator.
    def visitCombinator(self, ctx:css3Parser.CombinatorContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by css3Parser#simpleSelectorSequence.
    def visitSimpleSelectorSequence(self, ctx:css3Parser.SimpleSelectorSequenceContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by css3Parser#typeSelector.
    def visitTypeSelector(self, ctx:css3Parser.TypeSelectorContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by css3Parser#typeNamespacePrefix.
    def visitTypeNamespacePrefix(self, ctx:css3Parser.TypeNamespacePrefixContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by css3Parser#elementName.
    def visitElementName(self, ctx:css3Parser.ElementNameContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by css3Parser#universal.
    def visitUniversal(self, ctx:css3Parser.UniversalContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by css3Parser#className.
    def visitClassName(self, ctx:css3Parser.ClassNameContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by css3Parser#attrib.
    def visitAttrib(self, ctx:css3Parser.AttribContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by css3Parser#pseudo.
    def visitPseudo(self, ctx:css3Parser.PseudoContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by css3Parser#functionalPseudo.
    def visitFunctionalPseudo(self, ctx:css3Parser.FunctionalPseudoContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by css3Parser#expression.
    def visitExpression(self, ctx:css3Parser.ExpressionContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by css3Parser#negation.
    def visitNegation(self, ctx:css3Parser.NegationContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by css3Parser#negationArg.
    def visitNegationArg(self, ctx:css3Parser.NegationArgContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by css3Parser#goodOperator.
    def visitGoodOperator(self, ctx:css3Parser.GoodOperatorContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by css3Parser#badOperator.
    def visitBadOperator(self, ctx:css3Parser.BadOperatorContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by css3Parser#goodProperty.
    def visitGoodProperty(self, ctx:css3Parser.GoodPropertyContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by css3Parser#badProperty.
    def visitBadProperty(self, ctx:css3Parser.BadPropertyContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by css3Parser#knownRuleset.
    def visitKnownRuleset(self, ctx:css3Parser.KnownRulesetContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by css3Parser#unknownRuleset.
    def visitUnknownRuleset(self, ctx:css3Parser.UnknownRulesetContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by css3Parser#declarationList.
    def visitDeclarationList(self, ctx:css3Parser.DeclarationListContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by css3Parser#knownDeclaration.
    def visitKnownDeclaration(self, ctx:css3Parser.KnownDeclarationContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by css3Parser#unknownDeclaration.
    def visitUnknownDeclaration(self, ctx:css3Parser.UnknownDeclarationContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by css3Parser#prio.
    def visitPrio(self, ctx:css3Parser.PrioContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by css3Parser#value.
    def visitValue(self, ctx:css3Parser.ValueContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by css3Parser#expr.
    def visitExpr(self, ctx:css3Parser.ExprContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by css3Parser#knownTerm.
    def visitKnownTerm(self, ctx:css3Parser.KnownTermContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by css3Parser#unknownTerm.
    def visitUnknownTerm(self, ctx:css3Parser.UnknownTermContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by css3Parser#badTerm.
    def visitBadTerm(self, ctx:css3Parser.BadTermContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by css3Parser#function_.
    def visitFunction_(self, ctx:css3Parser.Function_Context):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by css3Parser#dxImageTransform.
    def visitDxImageTransform(self, ctx:css3Parser.DxImageTransformContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by css3Parser#hexcolor.
    def visitHexcolor(self, ctx:css3Parser.HexcolorContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by css3Parser#number.
    def visitNumber(self, ctx:css3Parser.NumberContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by css3Parser#percentage.
    def visitPercentage(self, ctx:css3Parser.PercentageContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by css3Parser#dimension.
    def visitDimension(self, ctx:css3Parser.DimensionContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by css3Parser#unknownDimension.
    def visitUnknownDimension(self, ctx:css3Parser.UnknownDimensionContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by css3Parser#any_.
    def visitAny_(self, ctx:css3Parser.Any_Context):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by css3Parser#unknownAtRule.
    def visitUnknownAtRule(self, ctx:css3Parser.UnknownAtRuleContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by css3Parser#unused.
    def visitUnused(self, ctx:css3Parser.UnusedContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by css3Parser#block.
    def visitBlock(self, ctx:css3Parser.BlockContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by css3Parser#nestedStatement.
    def visitNestedStatement(self, ctx:css3Parser.NestedStatementContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by css3Parser#groupRuleBody.
    def visitGroupRuleBody(self, ctx:css3Parser.GroupRuleBodyContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by css3Parser#supportsRule.
    def visitSupportsRule(self, ctx:css3Parser.SupportsRuleContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by css3Parser#supportsCondition.
    def visitSupportsCondition(self, ctx:css3Parser.SupportsConditionContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by css3Parser#supportsConditionInParens.
    def visitSupportsConditionInParens(self, ctx:css3Parser.SupportsConditionInParensContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by css3Parser#supportsNegation.
    def visitSupportsNegation(self, ctx:css3Parser.SupportsNegationContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by css3Parser#supportsConjunction.
    def visitSupportsConjunction(self, ctx:css3Parser.SupportsConjunctionContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by css3Parser#supportsDisjunction.
    def visitSupportsDisjunction(self, ctx:css3Parser.SupportsDisjunctionContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by css3Parser#supportsDeclarationCondition.
    def visitSupportsDeclarationCondition(self, ctx:css3Parser.SupportsDeclarationConditionContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by css3Parser#generalEnclosed.
    def visitGeneralEnclosed(self, ctx:css3Parser.GeneralEnclosedContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by css3Parser#url.
    def visitUrl(self, ctx:css3Parser.UrlContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by css3Parser#var_.
    def visitVar_(self, ctx:css3Parser.Var_Context):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by css3Parser#calc.
    def visitCalc(self, ctx:css3Parser.CalcContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by css3Parser#calcSum.
    def visitCalcSum(self, ctx:css3Parser.CalcSumContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by css3Parser#calcProduct.
    def visitCalcProduct(self, ctx:css3Parser.CalcProductContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by css3Parser#calcValue.
    def visitCalcValue(self, ctx:css3Parser.CalcValueContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by css3Parser#fontFaceRule.
    def visitFontFaceRule(self, ctx:css3Parser.FontFaceRuleContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by css3Parser#knownFontFaceDeclaration.
    def visitKnownFontFaceDeclaration(self, ctx:css3Parser.KnownFontFaceDeclarationContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by css3Parser#unknownFontFaceDeclaration.
    def visitUnknownFontFaceDeclaration(self, ctx:css3Parser.UnknownFontFaceDeclarationContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by css3Parser#keyframesRule.
    def visitKeyframesRule(self, ctx:css3Parser.KeyframesRuleContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by css3Parser#keyframeBlock.
    def visitKeyframeBlock(self, ctx:css3Parser.KeyframeBlockContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by css3Parser#keyframeSelector.
    def visitKeyframeSelector(self, ctx:css3Parser.KeyframeSelectorContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by css3Parser#viewport.
    def visitViewport(self, ctx:css3Parser.ViewportContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by css3Parser#counterStyle.
    def visitCounterStyle(self, ctx:css3Parser.CounterStyleContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by css3Parser#fontFeatureValuesRule.
    def visitFontFeatureValuesRule(self, ctx:css3Parser.FontFeatureValuesRuleContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by css3Parser#fontFamilyNameList.
    def visitFontFamilyNameList(self, ctx:css3Parser.FontFamilyNameListContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by css3Parser#fontFamilyName.
    def visitFontFamilyName(self, ctx:css3Parser.FontFamilyNameContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by css3Parser#featureValueBlock.
    def visitFeatureValueBlock(self, ctx:css3Parser.FeatureValueBlockContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by css3Parser#featureType.
    def visitFeatureType(self, ctx:css3Parser.FeatureTypeContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by css3Parser#featureValueDefinition.
    def visitFeatureValueDefinition(self, ctx:css3Parser.FeatureValueDefinitionContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by css3Parser#ident.
    def visitIdent(self, ctx:css3Parser.IdentContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by css3Parser#ws.
    def visitWs(self, ctx:css3Parser.WsContext):
        return self.visitChildren(ctx)



del css3Parser